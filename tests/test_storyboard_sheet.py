import base64
import importlib.util
import io
import json
import os
import re
from fractions import Fraction
from pathlib import Path, PureWindowsPath
import subprocess
import sys
import tempfile
import unittest
import zlib
from unittest import mock

from PIL import ExifTags, Image, ImageCms, PngImagePlugin

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'storyboard_sheet.py'


class StoryboardTest(unittest.TestCase):
    supports_file_access = (os.name == 'nt' or
                            (all(hasattr(os, name) for name in ('O_DIRECTORY', 'O_NOFOLLOW', 'O_NONBLOCK'))
                             and os.open in os.supports_dir_fd))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        Image.new('RGB', (40, 20), 'red').save(self.root / 'frame.png')
        self.shots = [dict(id=f'shot-{i}', keyframe='frame.png', duration_frames=24,
                           focal_length_mm=35, movement='pan', dialogue='<Hello & goodbye>',
                           action='action ' * 80) for i in range(1, 6)]
        self.manifest = self.root / 'shots.json'
        self.write()
        spec = importlib.util.spec_from_file_location('storyboard_sheet', SCRIPT)
        self.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.module
        spec.loader.exec_module(self.module)
        self.addCleanup(sys.modules.pop, spec.name, None)

    def parse(self):
        def read_frame(root_fd, parts, limit):
            return self.root.joinpath(*parts).read_bytes()

        with mock.patch.object(self.module, '_read_regular', side_effect=read_frame):
            return self.module._read_storyboard_data(self.manifest.read_bytes(), None)

    def write(self):
        self.manifest.write_text(json.dumps({'fps': {'numerator': 24000, 'denominator': 1001},
                                             'shots': self.shots}), encoding='utf-8')

    def embedded_png(self, out, number=1):
        html = (out / 'storyboard.html').read_text(encoding='utf-8')
        encoded = re.findall(r'alt="Keyframe" src="data:image/png;base64,([^"]+)', html)[number - 1]
        return base64.b64decode(encoded, validate=True)

    def test_deck_excludes_private_data(self):
        from test_silent_video_frame_color import chunk, chunk_kinds

        self.shots = self.shots[:1]
        self.write()
        path = self.root / 'frame.png'
        notes = PngImagePlugin.PngInfo()
        notes.add_text('Comment', 'private production note')
        for orientation in (1, 6):
            with self.subTest(orientation=orientation):
                exif = Image.Exif()
                exif[ExifTags.Base.Orientation] = orientation
                exif[ExifTags.Base.ImageDescription] = 'private description'
                Image.new('RGBA', (40, 20), (12, 34, 56, 78)).save(path, pnginfo=notes, exif=exif)
                with path.open('ab') as stream:
                    stream.write(b'private trailer')
                out = self.root / str(orientation)
                self.module.export(*self.parse(), out, '2x2')
                png = self.embedded_png(out)
                self.assertTrue(png.endswith(chunk(b'IEND', b'')))
                self.assertEqual(set(chunk_kinds(png)), {b'IHDR', b'IDAT', b'IEND'})
                with Image.open(io.BytesIO(png)) as embedded:
                    self.assertEqual(embedded.getpixel((0, 0)), (12, 34, 56, 78))

    def test_palette_transparency_ending_in_newline(self):
        self.shots = self.shots[:1]
        self.write()
        frame = Image.new('P', (2, 1))
        frame.putpalette([255, 255, 255, 0, 0, 0])
        frame.putpixel((1, 0), 1)
        frame.save(self.root / 'frame.png', transparency=bytes((0, 10)))
        out = self.root / 'output'
        self.module.export(*self.parse(), out, '2x2')
        with self.subTest(output='deck'), Image.open(io.BytesIO(self.embedded_png(out))) as embedded:
            self.assertEqual(embedded.getpixel((0, 0))[3], 0)
            self.assertEqual(embedded.getpixel((1, 0)), (0, 0, 0, 10))
        with self.subTest(output='sheet'), Image.open(out / 'page-001.png') as page:
            self.assertEqual(page.getpixel((460, 276)), (245, 245, 245))

    def test_reader_rejects_oversized_palette_transparency(self):
        from test_silent_video_frame_color import chunk, plain

        frame = Image.new('P', (1, 1))
        frame.putpalette(bytes(256 * 3))
        png = plain(frame)
        offset = png.index(b'IDAT') - 4
        (self.root / 'frame.png').write_bytes(png[:offset] + chunk(b'tRNS', bytes(257)) + png[offset:])
        with self.assertRaisesRegex(ValueError, 'palette tRNS'):
            self.parse()

    def test_low_depth_grayscale_transparency(self):
        from test_silent_video_frame_color import chunk, numbers, tagged

        self.shots = self.shots[:1]
        self.write()
        for depth in (2, 4):
            for orientation in (1, 2):
                with self.subTest(depth=depth, orientation=orientation):
                    header = numbers(2, 1) + bytes((depth, 0, 0, 0, 0))
                    # Pack transparent sample 1 followed by opaque sample 2.
                    row = bytes((0, (1 << (8 - depth)) | (2 << (8 - 2 * depth))))
                    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) +
                           chunk(b'IDAT', zlib.compress(row)) + chunk(b'IEND', b''))
                    exif = Image.Exif()
                    exif[ExifTags.Base.Orientation] = orientation
                    (self.root / 'frame.png').write_bytes(tagged(
                        png, (b'tRNS', b'\x00\x01'), (b'eXIf', exif.tobytes()[6:])))
                    out = self.root / f'{depth}-{orientation}'
                    self.module.export(*self.parse(), out, '2x2')
                    key = orientation - 1
                    gray = 510 // ((1 << depth) - 1)
                    with Image.open(out / 'page-001.png') as page:
                        self.assertEqual(page.getpixel((459 + key, 276)), (255,) * 3)
                        self.assertEqual(page.getpixel((460 - key, 276)), (gray,) * 3)
                    with Image.open(io.BytesIO(self.embedded_png(out))) as embedded:
                        rgba = embedded.convert('RGBA')
                        self.assertEqual(rgba.getpixel((key, 0))[3], 0)
                        self.assertEqual(rgba.getpixel((1 - key, 0)), (gray,) * 3 + (255,))

    def test_reader_and_export(self):
        module = self.module
        panels, fps = self.parse()
        self.assertEqual(fps, Fraction(24000, 1001))
        self.assertEqual([p.id for p in panels], [s['id'] for s in self.shots])
        self.assertIs(type(panels[0].duration_frames), int)
        out = self.root / 'output'
        module.export(panels, fps, out, '2x2')
        self.assertEqual(len(list(out.glob('page-*.png'))), 2)
        text = (out / 'storyboard.html').read_text(encoding='utf-8')
        self.assertEqual([text.index(s['id']) for s in self.shots], sorted(text.index(s['id']) for s in self.shots))
        self.assertIn('&lt;Hello &amp; goodbye&gt;', text)
        self.assertIn('1.001', text)
        self.assertEqual(text.count('alt="Keyframe"'), len(panels))
        with Image.open(io.BytesIO(self.embedded_png(out))) as embedded:
            self.assertEqual(embedded.size, (40, 20))
            self.assertEqual(embedded.convert('RGBA').getpixel((0, 0)), (255, 0, 0, 255))
        self.assertIn('@media print', text)
        for layout in ('3x2', '3x3'):
            target = self.root / layout
            module.export(panels, fps, target, layout)
            self.assertEqual(len(list(target.glob('page-*.png'))), 1)

    def test_print_sheets_fit_pages_with_long_captions(self):
        self.shots = [dict(self.shots[0], id=f'shot-{i}',
                           action='\n'.join(['line'] * 100) if i == 1 else 'end')
                      for i in range(1, 12)]
        self.write()
        panels, fps = self.parse()
        for layout, count in (('2x2', 3), ('3x2', 2), ('3x3', 2)):
            with self.subTest(layout=layout):
                out = self.root / layout
                self.module.export(panels, fps, out, layout)
                document = (out / 'storyboard.html').read_text(encoding='utf-8')
                sections = re.findall(r'<section class="page">(.*?)</section>', document, re.DOTALL)
                self.assertEqual(len(sections), count)
                for index, section in enumerate(sections, 1):
                    encoded = re.search(r'class="print-sheet"[^>]*base64,([^"]+)', section)
                    self.assertIsNotNone(encoded)
                    self.assertEqual(base64.b64decode(encoded.group(1)),
                                     (out / f'page-{index:03d}.png').read_bytes())
                if os.environ.get('HATCH_STORYBOARD_PRINT_TEST') == '1':
                    from playwright.sync_api import sync_playwright
                    with sync_playwright() as playwright:
                        browser = playwright.chromium.launch()
                        try:
                            page = browser.new_page()
                            page.goto((out / 'storyboard.html').as_uri(), wait_until='load')
                            pdf = page.pdf(prefer_css_page_size=True, print_background=True)
                        finally:
                            browser.close()
                    self.assertEqual(len(re.findall(rb'/Type\s*/Page\b', pdf)), count)

    def test_caption_spaces_reach_renderer(self):
        self.shots = [dict(self.shots[0], action='Enter\n    pause  here  \nExit')]
        self.write()
        panels, fps = self.parse()
        draw = self.module.ImageDraw.ImageDraw
        with mock.patch.object(draw, 'text', autospec=True, side_effect=draw.text) as render:
            self.module.export(panels, fps, self.root / 'output', '2x2')
        self.assertIn('    pause  here  ', [call.args[2] for call in render.call_args_list])

        font = self.module.ImageFont.load_default(size=22)
        probe = draw(Image.new('RGB', (1, 1)))
        text = '    pause' + ' ' * 40 + 'here  '
        lines = self.module._lines(probe, text, font, 80)
        self.assertEqual(''.join(lines), text)
        self.assertTrue(all(probe.textlength(line, font=font) <= 80 for line in lines))

    def test_reader_rejects_16_bit_grayscale(self):
        frame = Image.new('I;16', (2, 1), 16384)
        frame.putpixel((1, 0), 49152)
        frame.save(self.root / 'frame.png')
        with self.assertRaisesRegex(ValueError, '16-bit grayscale'):
            self.parse()

        Image.new('L', (2, 1), 64).save(self.root / 'frame.png')
        self.parse()

    def test_reader_rejects_16_bit_rgb_transparency_key(self):
        from test_silent_video_frame_color import chunk, numbers, tagged

        # Transparent black and opaque near-black become identical at 8 bits.
        header = numbers(2, 1) + bytes((16, 2, 0, 0, 0))
        row = b'\x00' + bytes(6) + b'\x00\x01' * 3
        png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) +
               chunk(b'IDAT', zlib.compress(row)) + chunk(b'IEND', b''))
        path = self.root / 'frame.png'
        keyed = tagged(png, (b'tRNS', bytes(6)))
        path.write_bytes(keyed)
        with self.assertRaisesRegex(ValueError, '16-bit RGB.*tRNS'):
            self.parse()

        # Pillow can use the second header to decode 16-bit pixels.
        first = numbers(2, 1) + bytes((8, 2, 0, 0, 0))
        path.write_bytes(keyed[:8] + chunk(b'IHDR', first) + keyed[8:])
        with self.assertRaisesRegex(ValueError, 'IHDR'):
            self.parse()

        path.write_bytes(png)
        self.parse()
        Image.new('RGB', (2, 1)).save(path, transparency=(0, 0, 0))
        self.parse()

    def test_reader_rejects_profiled_16_bit_rgb_and_rgba(self):
        from test_silent_video_frame_color import SRGB_COLORANTS, chunk, icc_profile, numbers, tagged

        profile = b'Linear RGB\0\0' + zlib.compress(icc_profile(*SRGB_COLORANTS, (1.0,)))
        self.shots[-1]['keyframe'] = 'last.png'
        self.write()
        path = self.root / 'last.png'
        for mode, color_type, alpha in (('RGB', 2, b''), ('RGBA', 6, b'\xff\xff')):
            with self.subTest(mode=mode):
                out = self.root / mode
                header = numbers(2, 1) + bytes((16, color_type, 0, 0, 0))
                # Linear samples 0 and 255 map to sRGB levels 0 and 13.
                # Pillow discards the low bytes and decodes both pixels as black.
                row = b'\0' + bytes(6) + alpha + b'\0\xff' * 3 + alpha
                png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) +
                       chunk(b'IDAT', zlib.compress(row)) + chunk(b'IEND', b''))
                path.write_bytes(png)
                self.parse()

                path.write_bytes(tagged(png, (b'iCCP', profile)))
                with self.assertRaisesRegex(ValueError, '16-bit.*ICC.*sRGB'):
                    self.module.export(*self.parse(), out, '2x2')
                self.assertFalse(out.exists())

    def test_reader_rejects_profiled_grayscale_and_16_bit_grayscale_alpha(self):
        from test_silent_video_frame_color import SRGB_COLORANTS, chunk, icc_profile, numbers, tagged

        profile = b'Linear RGB\0\0' + zlib.compress(icc_profile(*SRGB_COLORANTS, (1.0,)))
        self.shots[-1]['keyframe'] = 'last.png'
        self.write()
        path = self.root / 'last.png'
        cases = (
            ('LA16', 16, 4, b'\0\0\0\xff\xff\0\xff\xff\xff', True),
            ('LA8', 8, 4, b'\0\0\xff\xff\xff', True),
            ('L8', 8, 0, b'\0\0\xff', True),
            ('L16', 16, 0, b'\0\0\0\0\xff', False),
        )
        for label, depth, color_type, row, unprofiled_ok in cases:
            with self.subTest(case=label):
                out = self.root / label
                header = numbers(2, 1) + bytes((depth, color_type, 0, 0, 0))
                png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) +
                       chunk(b'IDAT', zlib.compress(row)) + chunk(b'IEND', b''))
                path.write_bytes(png)
                if unprofiled_ok:
                    self.parse()

                path.write_bytes(tagged(png, (b'iCCP', profile)))
                with self.assertRaisesRegex(ValueError, 'RGB ICC profile on an RGB or palette PNG'):
                    self.module.export(*self.parse(), out, '2x2')
                self.assertFalse(out.exists())

    def test_reader_requires_one_initial_png_header(self):
        from test_silent_video_frame_color import chunk, tagged

        path = self.root / 'frame.png'
        png = path.read_bytes()
        header = png[16:29]
        for case, data in (
            ('misplaced', png[:8] + chunk(b'tEXt', b'Comment\0note') + png[8:]),
            ('oversized', png[:8] + chunk(b'IHDR', header + b'\0') + png[33:]),
            ('after pixels', tagged(png, (b'IHDR', header), after_pixels=True)),
        ):
            with self.subTest(case=case):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, 'IHDR'):
                    self.parse()

    def test_sheet_uses_deck_icc_rendering_intent(self):
        from test_silent_video_frame_color import icc_display_profile, numbers, srgb_lookup

        self.shots = self.shots[:1]
        self.write()
        # Make mid-gray darker for perceptual and lighter for saturation.
        tags = {b'wtpt': b'XYZ \0\0\0\0' + numbers(63190, 65536, 54061),
                b'A2B0': srgb_lookup(111 if 112 <= code <= 143 else code for code in range(256)),
                b'A2B1': srgb_lookup(range(256)),
                b'A2B2': srgb_lookup(144 if 112 <= code <= 143 else code for code in range(256))}
        for intent in (ImageCms.Intent.RELATIVE_COLORIMETRIC, ImageCms.Intent.SATURATION):
            with self.subTest(intent=intent.name):
                profile = icc_display_profile(tags, intent)
                Image.new('RGB', (40, 20), (127,) * 3).save(self.root / 'frame.png', icc_profile=profile)
                out = self.root / intent.name
                self.module.export(*self.parse(), out, '2x2')
                with Image.open(io.BytesIO(self.embedded_png(out))) as embedded:
                    self.assertEqual(embedded.info['icc_profile'], profile)
                    source = ImageCms.ImageCmsProfile(io.BytesIO(embedded.info['icc_profile']))
                    converted = ImageCms.profileToProfile(embedded, source, ImageCms.createProfile('sRGB'),
                                                          renderingIntent=ImageCms.getDefaultIntent(source))
                    expected = converted.getpixel((0, 0))[:3]
                with Image.open(out / 'page-001.png') as page:
                    self.assertEqual(page.getpixel((460, 277)), expected)

    def test_icc_color_and_alpha_match_deck(self):
        from test_silent_video_frame_color import SRGB_COLORANTS, icc_profile

        profile = icc_profile(*SRGB_COLORANTS, (1.0,))
        self.shots = self.shots[:1]
        self.write()
        for mode, alpha, orientation in [('RGB', 255, 1), ('RGBA', 128, 6), ('P', 64, 1)]:
            with self.subTest(mode=mode):
                if mode == 'P':
                    frame = Image.new('P', (40, 20))
                    frame.putpalette([128, 128, 128])
                    frame.info['transparency'] = bytes([alpha])
                else:
                    frame = Image.new(mode, (40, 20), (128, 128, 128, alpha))
                exif = Image.Exif()
                exif[ExifTags.Base.Orientation] = orientation
                frame.save(self.root / 'frame.png', icc_profile=profile, exif=exif)
                panels, fps = self.parse()
                out = self.root / mode
                self.module.export(panels, fps, out, '2x2')
                with Image.open(io.BytesIO(self.embedded_png(out))) as embedded:
                    self.assertEqual(embedded.info['icc_profile'], profile)
                    self.assertEqual(embedded.convert('RGBA').getpixel((0, 0)), (128, 128, 128, alpha))
                # Linear 128 maps to sRGB 188 before compositing over white.
                expected = round(188 * alpha / 255 + 255 - alpha)
                with Image.open(out / 'page-001.png') as page:
                    for channel in page.getpixel((460, 277)):
                        self.assertAlmostEqual(channel, expected, delta=1)

    def test_reader_rejects_unsupported_color(self):
        from test_silent_video_frame_color import numbers, plain, tagged

        frame = Image.new('RGB', (2, 2))
        frame.save(self.root / 'frame.png', icc_profile=b'invalid')
        with self.subTest(kind='ICC'):
            with self.assertRaisesRegex(ValueError, 'ICC'):
                self.parse()
        for kind, value in [(b'gAMA', numbers(100000)),
                            (b'cHRM', numbers(31270, 32900, 68000, 32000, 26500, 69000, 15000, 6000)),
                            (b'cICP', bytes((9, 16, 0, 1)))]:
            with self.subTest(kind=kind):
                (self.root / 'frame.png').write_bytes(tagged(plain(frame), (kind, value)))
                with self.assertRaisesRegex(ValueError, 'sRGB'):
                    self.parse()

    def test_only_real_srgb_overrides_linear_gamma(self):
        from test_silent_video_frame_color import numbers, plain, tagged

        path = self.root / 'frame.png'
        linear = tagged(plain(Image.new('RGB', (2, 2), (128,) * 3)), (b'gAMA', numbers(100000)))
        for kind, value, late in ((b'tEXt', b'srgb\0no', False),
                                  (b'tEXt', b'srgb\0no', True),
                                  (b'sRGB', b'\x04', False),
                                  (b'sRGB', b'\0\0', False),
                                  (b'sRGB', b'\0', True)):
            with self.subTest(kind=kind, value=value, late=late):
                path.write_bytes(tagged(linear, (kind, value), after_pixels=late))
                with self.assertRaisesRegex(ValueError, 'sRGB|srgb'):
                    self.parse()

        path.write_bytes(tagged(linear, (b'sRGB', b'\0'), (b'tEXt', b'Comment\0srgb=no')))
        self.parse()

    def test_png_text_cannot_replace_image_settings(self):
        from test_silent_video_frame_color import plain, tagged

        png = tagged(plain(Image.new('RGB', (2, 2))), (b'sRGB', b'\0'), (b'tRNS', bytes(6)))
        for keyword in (b'gamma', b'chromaticity', b'icc_profile', b'transparency',
                        b'exif', b'xmp', b'interlace', b'bbox'):
            for kind, suffix in ((b'zTXt', b'\0\0' + zlib.compress(b'no')),
                                 (b'iTXt', b'\0\0\0\0\0no')):
                with self.subTest(keyword=keyword, kind=kind):
                    (self.root / 'frame.png').write_bytes(tagged(
                        png, (kind, keyword + suffix), after_pixels=kind == b'iTXt'))
                    with self.assertRaisesRegex(ValueError, 'PNG text'):
                        self.parse()

    def test_last_shot_bad_exif_crc_rejected_before_output(self):
        from test_silent_video_frame_color import chunk

        self.shots[-1]['keyframe'] = 'last.png'
        self.write()
        last = self.root / 'last.png'
        png = (self.root / 'frame.png').read_bytes()
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 1
        upright = chunk(b'eXIf', exif.tobytes()[6:])
        exif[ExifTags.Base.Orientation] = 3
        rotated = chunk(b'eXIf', exif.tobytes()[6:])

        # Change one orientation bit after IDAT but keep the upright CRC.
        last.write_bytes(png[:-12] + rotated[:-4] + upright[-4:] + png[-12:])
        out = self.root / 'output'
        with self.assertRaisesRegex(ValueError, 'CRC'):
            self.module.export(*self.parse(), out, '2x2')
        self.assertFalse(out.exists())

        last.write_bytes(png[:-12] + rotated + png[-12:])
        panels, _ = self.parse()
        self.assertEqual(panels[-1].orientation, 3)

    def test_reader_checks_png_chunk_crcs(self):
        path = self.root / 'frame.png'
        png = path.read_bytes()
        for kind, index in (('IHDR', 32), ('IDAT', -13), ('IEND', -1)):
            with self.subTest(kind=kind):
                damaged = bytearray(png)
                damaged[index] ^= 1
                path.write_bytes(damaged)
                with self.assertRaisesRegex(ValueError, 'CRC'):
                    self.parse()

    def test_reader_requires_complete_png_chunks(self):
        from test_silent_video_frame_color import chunk, numbers

        path = self.root / 'frame.png'
        body = path.read_bytes()[:-12]
        for case, tail in (
            ('missing end', b''),
            ('short header', numbers(0) + b'IEN'),
            ('short payload', numbers(100) + b'tEXtComment'),
            ('short CRC', chunk(b'IEND', b'')[:-1]),
            ('nonempty end', chunk(b'IEND', b'x')),
        ):
            with self.subTest(case=case):
                path.write_bytes(body + tail)
                with self.assertRaisesRegex(ValueError, 'invalid keyframe PNG'):
                    self.parse()

    def test_later_malformed_exif_allows_retry(self):
        from test_silent_video_frame_color import tagged

        png = (self.root / 'frame.png').read_bytes()
        self.shots[4]['keyframe'] = 'last.png'
        self.write()
        last = self.root / 'last.png'
        out = self.root / 'retry-output'

        last.write_bytes(tagged(png, (b'tEXt', b'Raw profile type exif\0\nexif\n1\nzz'), after_pixels=True))
        with self.assertRaises(ValueError) as error:
            self.module.export(*self.parse(), out, '2x2')
        self.assertFalse(out.exists())
        self.assertIn('EXIF', str(error.exception))

        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        profile = exif.tobytes()
        raw = f'\nexif\n{len(profile)}\n{profile.hex()}\n'.encode()
        last.write_bytes(tagged(png, (b'tEXt', b'Raw profile type exif\0' + raw), after_pixels=True))
        self.module.export(*self.parse(), out, '2x2')
        self.assertEqual(len(list(out.glob('page-*.png'))), 2)
        with Image.open(io.BytesIO(self.embedded_png(out, number=5))) as embedded:
            self.assertEqual(embedded.size, (20, 40))

    def test_reader_rejects_invalid_exif(self):
        from test_silent_video_frame_color import tagged

        path = self.root / 'frame.png'
        png = path.read_bytes()
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 9
        for data in (b'bad', b'II*\0', b'II*\0\x08\0\0\0', exif.tobytes()[6:]):
            with self.subTest(data=data):
                path.write_bytes(tagged(png, (b'eXIf', data)))
                with self.assertRaisesRegex(ValueError, 'EXIF'):
                    self.parse()

    def test_exif_orientation_matches_sheet_and_deck(self):
        self.shots = self.shots[:1]
        self.write()
        frame = Image.new('RGB', (40, 20))
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        for point, color in zip(((0, 0), (39, 0), (0, 19), (39, 19)), colors):
            frame.putpixel(point, color)
        for orientation, size, order in ((6, (20, 40), (2, 0, 3, 1)),
                                          (2, (40, 20), (1, 0, 3, 2))):
            with self.subTest(orientation=orientation):
                exif = Image.Exif()
                exif[ExifTags.Base.Orientation] = orientation
                frame.save(self.root / 'frame.png', exif=exif)
                panels, fps = self.parse()
                out = self.root / str(orientation)
                self.module.export(panels, fps, out, '2x2')
                with Image.open(io.BytesIO(self.embedded_png(out))) as embedded:
                    embedded.load()
                    self.assertEqual(embedded.size, size)
                    self.assertEqual(embedded.getexif().get(ExifTags.Base.Orientation, 1), 1)
                    embedded = embedded.convert('RGB')
                    w, h = size
                    corners = ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))
                    self.assertEqual([embedded.getpixel(pt) for pt in corners], [colors[i] for i in order])
                    with Image.open(out / 'page-001.png') as page:
                        # Center of the first image slot in the 2x2 layout.
                        x, y = 460 - w // 2, 277 - h // 2
                        self.assertEqual(page.crop((x, y, x + w, y + h)).tobytes(), embedded.tobytes())

    def assert_manifest_error(self, text, message):
        self.manifest.write_text(text, encoding='utf-8')
        with self.subTest(interface='reader'):
            with self.assertRaises(ValueError) as error:
                self.parse()
            self.assertEqual(str(error.exception), message)
        if self.supports_file_access:
            with self.subTest(interface='cli'), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / 'output'
                result = subprocess.run([sys.executable, str(SCRIPT), str(self.manifest), str(out)],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stderr, f'error: {message}\n')
                self.assertFalse(out.exists())

    def test_duplicate_manifest_keys(self):
        # Insert a second member directly into the JSON so both values survive.
        text = self.manifest.read_text(encoding='utf-8')
        for key, extra in (
            ('shots', '"shots":' + json.dumps([self.shots[-1]]) + ','),
            ('dialogue', '"dialogue":"First line",'),
            ('numerator', r'"\u006eumerator":30,'),
        ):
            with self.subTest(key=key):
                member = f'"{key}":'
                duplicate = text.replace(member, extra + member, 1)
                self.assert_manifest_error(duplicate, f'duplicate JSON key: "{key}"')

    def test_deeply_nested_manifest(self):
        nested = '[' * 10_000 + json.dumps(self.shots[0]) + ']' * 10_000
        text = '{"fps":{"numerator":24,"denominator":1},"shots":' + nested + '}'
        self.assert_manifest_error(text, 'manifest is nested too deeply')

    def test_file_access_or_explicit_refusal(self):
        if self.supports_file_access:
            panels, fps = self.module.read_storyboard(self.manifest)
            self.assertEqual((len(panels), fps), (5, Fraction(24000, 1001)))
            out = self.root / 'cli-output'
            result = subprocess.run([sys.executable, str(SCRIPT), str(self.manifest), str(out)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((out / 'storyboard.html').is_file())
            self.assertTrue((out / 'page-001.png').is_file())
            self.shots[0]['focal_length_mm'] = 10**309
            self.write()
            invalid_out = self.root / 'invalid-output'
            result = subprocess.run([sys.executable, str(SCRIPT), str(self.manifest), str(invalid_out)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertRegex(result.stderr, r'^error: focal_length_mm .*10000\n$')
            self.assertFalse(invalid_out.exists())
        else:
            with self.assertRaisesRegex(ValueError, 'secure input file access is not supported'):
                self.module.read_storyboard(self.manifest)
        if os.name != 'nt':
            with mock.patch.object(self.module.os, 'supports_dir_fd', set()):
                with self.assertRaisesRegex(ValueError, 'secure input file access is not supported'):
                    self.module.read_storyboard(self.manifest)

    def test_escape_and_symlink(self):
        for path in ('../outside.png', 'C:\\outside.png', '/outside.png', 'nested/../../outside.png'):
            with self.subTest(path=path):
                self.shots[0]['keyframe'] = path
                self.write()
                with self.assertRaisesRegex(ValueError, 'within the input root'):
                    self.parse()
        with mock.patch.object(self.module, 'Path', PureWindowsPath):
            with self.assertRaisesRegex(ValueError, 'within the input root'):
                self.module._keyframe(None, '/outside.png')
        supported = (hasattr(os, 'O_NOFOLLOW') and os.open in os.supports_dir_fd)
        if supported:
            outside = self.root.parent / (self.root.name + '-outside.png')
            Image.new('RGB', (1, 1)).save(outside)
            self.addCleanup(outside.unlink, missing_ok=True)
            (self.root / 'link.png').symlink_to(outside)
            self.shots[0]['keyframe'] = 'link.png'
            self.write()
            with self.assertRaises((OSError, ValueError)):
                self.module.read_storyboard(self.manifest)

    def test_unsupported_caption_rejected_before_output(self):
        for field in ('id', 'movement', 'dialogue', 'action'):
            with self.subTest(field=field):
                old = self.shots[0][field]
                self.shots[0][field] = 'こんにちは'
                self.write()
                panels, fps = self.parse()
                out = self.root / 'unicode-output'
                with self.assertRaisesRegex(ValueError, 'unsupported'):
                    self.module.export(panels, fps, out, '2x2')
                self.assertFalse(out.exists())
                self.shots[0][field] = old

    def test_later_oversized_page_allows_retry(self):
        self.shots[4]['action'] = '\n' * 500
        self.write()
        panels, fps = self.parse()
        out = self.root / 'retry-output'
        with self.assertRaisesRegex(ValueError, 'page exceeds the output pixel limit'):
            self.module.export(panels, fps, out, '2x2')
        self.assertFalse(out.exists())
        self.shots[4]['action'] = 'fixed'
        self.write()
        panels, fps = self.parse()
        self.module.export(panels, fps, out, '2x2')
        self.assertEqual(len(list(out.glob('page-*.png'))), 2)
        self.assertTrue((out / 'storyboard.html').is_file())

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'FIFOs require POSIX')
    def test_fifo_inputs_do_not_block(self):
        fifo = self.root / 'pipe.png'
        os.mkfifo(fifo)
        self.shots[0]['keyframe'] = fifo.name
        self.write()
        for manifest in (self.manifest, fifo):
            with self.subTest(manifest=manifest.name):
                result = subprocess.run([sys.executable, str(SCRIPT), str(manifest), str(self.root / 'out')],
                                        capture_output=True, text=True, timeout=5)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('regular file', result.stderr)
                self.assertFalse((self.root / 'out').exists())

    @unittest.skipUnless(os.name == 'nt' or (hasattr(os, 'O_NOFOLLOW') and os.open in os.supports_dir_fd),
                         'secure directory-relative opens required')
    def test_replacement_with_symlink_is_rejected(self):
        spec = importlib.util.spec_from_file_location('storyboard_sheet_race', SCRIPT)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        outside = self.root.parent / (self.root.name + '-outside')
        outside.mkdir()
        self.addCleanup(outside.rmdir)
        self.addCleanup(lambda: (outside / 'frame.png').unlink(missing_ok=True))
        Image.new('RGB', (1, 1)).save(outside / 'frame.png')
        if os.name == 'nt':
            probe = self.root / 'symlink-probe'
            try:
                probe.symlink_to(outside, target_is_directory=True)
                probe.unlink()
            except OSError as exc:
                self.skipTest(f'symlinks unavailable: {exc}')
        nested = self.root / 'valid'
        nested.mkdir()
        Image.new('RGB', (1, 1)).save(nested / 'frame.png')
        self.shots[0]['keyframe'] = 'valid/frame.png'
        self.write()
        self.assertEqual(len(module.read_storyboard(self.manifest)[0]), len(self.shots))
        for parent in (False, True):
            with self.subTest(parent=parent):
                folder = self.root / ('nested' if parent else 'direct')
                folder.mkdir()
                frame = folder / 'frame.png'
                Image.new('RGB', (1, 1)).save(frame)
                self.shots[0]['keyframe'] = f'{folder.name}/frame.png'
                self.write()
                original = module._read_regular
                def replace_before_open(root_fd, parts, limit):
                    if len(parts) > 1:
                        if parent:
                            frame.unlink()
                            folder.rmdir()
                            folder.symlink_to(outside, target_is_directory=True)
                        else:
                            frame.unlink()
                            frame.symlink_to(outside / 'frame.png')
                    return original(root_fd, parts, limit)
                with mock.patch.object(module, '_read_regular', side_effect=replace_before_open):
                    with self.assertRaises((OSError, ValueError)):
                        module.read_storyboard(self.manifest)

    def test_windows_junction_replacement_is_rejected(self):
        if os.name != 'nt':
            return
        outside = self.root / 'outside'
        outside.mkdir()
        Image.new('RGB', (1, 1)).save(outside / 'frame.png')
        folder = self.root / 'nested'
        folder.mkdir()
        frame = folder / 'frame.png'
        Image.new('RGB', (1, 1)).save(frame)
        self.shots[0]['keyframe'] = 'nested/frame.png'
        self.write()
        self.assertEqual(len(self.module.read_storyboard(self.manifest)[0]), len(self.shots))
        original = self.module._read_regular

        def replace_before_open(root, parts, limit):
            if len(parts) > 1:
                frame.unlink()
                folder.rmdir()
                subprocess.run(['cmd', '/c', 'mklink', '/J', str(folder), str(outside)],
                               check=True, capture_output=True)
            return original(root, parts, limit)

        try:
            with mock.patch.object(self.module, '_read_regular', side_effect=replace_before_open):
                with self.assertRaises((OSError, ValueError)):
                    self.module.read_storyboard(self.manifest)
        finally:
            if folder.is_junction():
                folder.rmdir()

    def test_invalid_records(self):
        for field, value, message in [('duration_frames', True, 'duration_frames'),
                                      ('keyframe', '/tmp/frame.png', 'input root'),
                                      ('focal_length_mm', -1, 'focal_length_mm'),
                                      ('focal_length_mm', 10**309, 'focal_length_mm'),
                                      ('focal_length_mm', float('inf'), 'focal_length_mm'),
                                      ('focal_length_mm', float('nan'), 'focal_length_mm'),
                                      ('dialogue', 'x' * 5000, 'dialogue')]:
            with self.subTest(field=field, value=value), mock.patch.dict(self.shots[0], {field: value}):
                self.write()
                with self.assertRaisesRegex(ValueError, message):
                    self.parse()

if __name__ == '__main__':
    unittest.main()
