"""What a source frame may say about its color, and what the encoder gets of it.

No media tool runs here, so the result is the same for every FFmpeg version.
"""
import hashlib
import io
from itertools import product
from pathlib import Path
import struct
import sys
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch
import zlib

from PIL import Image, ImageChops, ImageCms, features

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video as video
from production_render import render_shot
from test_production_render import fixture_project

FPS = {'numerator': 24, 'denominator': 1}


def chunk(kind, value):
    return struct.pack('>I', len(value)) + kind + value + struct.pack('>I', zlib.crc32(kind + value))


def numbers(*values):
    return struct.pack('>%dI' % len(values), *values)


def chunk_kinds(data):
    kinds, offset = [], 8
    while offset < len(data):
        kinds.append(data[offset+4:offset+8])
        offset += 12 + int.from_bytes(data[offset:offset+4], 'big')
    return kinds


def plain(image):
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    return stream.getvalue()


def tagged(data, *chunks, after_pixels=False):
    """Put chunks after the header, or between the pixels and the end."""
    place = len(data) - 12 if after_pixels else 33
    return data[:place] + b''.join(chunk(*item) for item in chunks) + data[place:]


def icc_profile(red, green, blue, curve):
    """Small display profile: three colorants (D50) and one curve.

    Its white point tag says D65, like in the widespread HP and Microsoft
    sRGB profile. That must not count as another color.
    """
    def fixed(*values):
        return struct.pack('>%di' % len(values), *(round(value * 65536) for value in values))

    if isinstance(curve, bytes):
        tone = curve
    else:
        kind = 0 if len(curve) == 1 else 3
        tone = b'para\0\0\0\0' + struct.pack('>HH', kind, 0) + fixed(*curve)
    tags = {b'rXYZ': b'XYZ \0\0\0\0' + fixed(*red), b'gXYZ': b'XYZ \0\0\0\0' + fixed(*green),
            b'bXYZ': b'XYZ \0\0\0\0' + fixed(*blue), b'rTRC': tone, b'gTRC': tone, b'bTRC': tone,
            b'wtpt': b'XYZ \0\0\0\0' + fixed(.9505, 1, 1.0891)}
    return icc_display_profile(tags)


def icc_display_profile(tags, intent=ImageCms.Intent.PERCEPTUAL):
    table, body, start = b'', b'', 132 + 12 * len(tags)
    for name, value in tags.items():
        table += name + struct.pack('>II', start + len(body), len(value))
        body += value + bytes(-len(value) % 4)
    white = struct.pack('>3i', *(round(value * 65536) for value in (.9642, 1, .8249)))
    header = (struct.pack('>I', start + len(body)) + bytes(4) + bytes((2, 16, 0, 0)) + b'mntrRGB XYZ ' +
              bytes(12) + b'acsp' + bytes(24) + numbers(intent) + white + bytes(48))
    return header + struct.pack('>I', len(tags)) + table + body


SRGB_COLORANTS = ((.43607, .22249, .01392), (.38515, .71687, .09708), (.14307, .06061, .7141))
P3_COLORANTS = ((.51512, .2412, -.00105), (.29198, .69225, .04189), (.1571, .06657, .78407))
SRGB_CURVE = (2.4, 1/1.055, .055/1.055, 1/12.92, .04045)


def srgb_sample(code):
    value = code / 255
    linear = value / 12.92 if value <= .04045 else ((value + .055) / 1.055)**2.4
    return round(linear * 65535)


def srgb_lookup(codes):
    """ICC lut16Type with sRGB input curves and a D50 XYZ color cube."""
    matrix = tuple(65536 if i % 4 == 0 else 0 for i in range(9))
    inputs = struct.pack('>256H', *(srgb_sample(code) for code in codes)) * 3
    cube = b''.join(struct.pack('>3H', *(round(32768 * sum(c * v for c, v in zip(corner, axis)))
                                       for axis in zip(*SRGB_COLORANTS)))
                    for corner in product((0, 1), repeat=3))
    outputs = struct.pack('>2H', 0, 65535) * 3
    return b'mft2\0\0\0\0\3\3\2\0' + numbers(*matrix) + struct.pack('>2H', 256, 2) + inputs + cube + outputs


def iccp(profile, name=b'any name'):
    return b'iCCP', name + b'\0\0' + zlib.compress(profile)


SRGB = (b'sRGB', b'\0')
GAMMA = (b'gAMA', numbers(45455))
# An EXIF block that asks for a quarter turn, which only some readers obey.
TURNED = (b'eXIf', b'MM\0*\0\0\0\x08\0\1\1\x12\0\3\0\0\0\1\0\6\0\0\0\0\0\0')
PRIMARIES = (b'cHRM', numbers(31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000))


class FrameColor(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='silent-color-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.plain = [plain(Image.new('RGB', (16, 8), (index * 40, 90, 200))) for index in range(3)]

    def write(self, frames):
        names = ['%d.png' % index for index in range(len(frames))]
        for name, data in zip(names, frames):
            (self.root / name).write_bytes(data)
        return names

    def private_copies(self, request, root):
        directory = self.root / 'private'
        directory.mkdir()
        inventory = video._snapshot(request, root, directory)
        copies = [(directory / item['path']).read_bytes() for item in inventory]
        self.assertEqual({path.name for path in directory.iterdir()}, {item['path'] for item in inventory})
        for item, data in zip(inventory, copies):
            self.assertEqual((item['bytes'], item['sha256']), (len(data), hashlib.sha256(data).hexdigest()))
        return copies

    def assert_rejected_on_read(self, names, request, message):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for label, read in (
                    ('admission', lambda: video.build_source(self.root, names, FPS)),
                    ('verification', lambda: video._snapshot(request, self.root, None)),
                    ('staging', lambda: video._snapshot(request, self.root, directory))):
                with self.subTest(path=label), self.assertRaisesRegex(ValueError, message):
                    read()
            self.assertFalse((directory / ('%06d.png' % request['source']['frames'][-1]['index'])).exists())

    def test_production_render_reaches_the_encoder_without_its_color_chunk(self):
        bundle = fixture_project(self.root / 'project')
        bundle['project']['render']['background'] = '#203040ff'
        render = self.root / 'render'
        manifest = render_shot(bundle, 'first', render)
        originals = [(render / frame['path']).read_bytes() for frame in manifest['frames']]
        self.assertTrue(all(b'sRGB' in chunk_kinds(data) for data in originals))
        source = video.source_from_production(render)
        self.assertEqual([frame['sha256'] for frame in source['frames']],
                         [hashlib.sha256(data).hexdigest() for data in originals])
        copies = self.private_copies(video.make_request(source), render)
        self.assertEqual(len(copies), len(originals))
        for original, copy in zip(originals, copies):
            self.assertLessEqual(set(chunk_kinds(copy)), {b'IHDR', b'IDAT', b'IEND'})
            with Image.open(io.BytesIO(original)) as before, Image.open(io.BytesIO(copy)) as after:
                self.assertEqual((before.mode, before.size, before.tobytes()),
                                 (after.mode, after.size, after.tobytes()))

    def test_frames_that_say_srgb_reach_the_encoder_as_their_untagged_copy(self):
        accepted = {
            'nothing': (), 'sRGB': (SRGB,), 'other intent': ((b'sRGB', b'\3'),), 'gAMA': (GAMMA,), 'cHRM': (PRIMARIES,),
            'all three': (SRGB, GAMMA, PRIMARIES), 'cICP': ((b'cICP', bytes((1, 13, 0, 1))),),
            'cICP unspecified primaries': ((b'cICP', bytes((2, 13, 0, 1))),),
            'cICP unspecified transfer': ((b'cICP', bytes((1, 2, 0, 1))),),
            'cICP both unspecified': ((b'cICP', bytes((2, 2, 0, 1))),),
            'ImageReady gAMA': ((b'gAMA', numbers(45000)),),
            'gAMA lower bound': ((b'gAMA', numbers(44455)),),
            'gAMA upper bound': ((b'gAMA', numbers(46455)),),
            'cHRM upper deviation': ((b'cHRM', numbers(31370, 32900, 64000, 33000, 30000, 60000, 15000, 6000)),),
            'other rounding': ((b'gAMA', numbers(45454)),
                               (b'cHRM', numbers(31269, 32899, 63999, 33001, 30000, 60000, 15000, 5999))),
            'own ICC profile': (iccp(icc_profile(*SRGB_COLORANTS, SRGB_CURVE)),),
            'library ICC profile': (iccp(ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()),),
            'not about color': ((b'pHYs', numbers(2835, 2835) + b'\1'), (b'tEXt', b'Comment\0cICP iCCP'), TURNED),
        }
        for mode in ('RGB', 'RGBA'):
            for label, chunks in accepted.items():
                for after_pixels in (False, True):
                    with self.subTest(mode=mode, color=label, after_pixels=after_pixels), \
                            tempfile.TemporaryDirectory() as directory:
                        self.plain = [plain(Image.new(mode, (16, 8), (index * 40, 90, 200, 255)[:len(mode)]))
                                      for index in range(3)]
                        names = self.write([tagged(data, *chunks, after_pixels=after_pixels) for data in self.plain])
                        request = video.make_request(video.build_source(self.root, names, FPS))
                        video._snapshot(request, self.root, Path(directory))
                        self.assertEqual([path.read_bytes() for path in sorted(Path(directory).iterdir())], self.plain)

    def test_all_idat_chunks_reach_the_encoder_byte_for_byte(self):
        original = self.plain[0]
        self.assertEqual(chunk_kinds(original), [b'IHDR', b'IDAT', b'IEND'])
        pixels = original[41:-16]
        midpoint = len(pixels) // 2
        split = original[:33] + chunk(b'IDAT', pixels[:midpoint]) + chunk(b'IDAT', pixels[midpoint:]) + original[-12:]
        names = self.write([tagged(split, SRGB)])
        request = video.make_request(video.build_source(self.root, names, FPS))
        self.assertEqual(self.private_copies(request, self.root), [split])

    def test_empty_idat_chunks_do_not_accumulate_in_memory(self):
        original = self.plain[0]
        names = self.write([original])
        source = video.build_source(self.root, names, FPS)
        split = original[:33] + chunk(b'IDAT', b'') * 65536 + original[33:]
        frame = tagged(split, SRGB)
        self.write([frame])
        source['frames'][0].update(sha256=hashlib.sha256(frame).hexdigest(), bytes=len(frame))
        request = video.make_request(source)
        directory = self.root / 'private'
        directory.mkdir()
        # Bound the reader's initial allocation so the measurement includes the
        # input bytes and catches extra allocations proportional to chunk count.
        with patch.object(video, 'MAX_FRAME_BYTES', len(frame)):
            for label, read in (
                    ('admission', lambda: video.build_source(self.root, names, FPS)),
                    ('verification', lambda: video._snapshot(request, self.root, None)),
                    ('staging', lambda: video._snapshot(request, self.root, directory))):
                with self.subTest(path=label):
                    tracemalloc.start()
                    try:
                        read()
                        _, peak = tracemalloc.get_traced_memory()
                    finally:
                        tracemalloc.stop()
                    self.assertLess(peak, 2 * 1024**2, f'Observed {peak} bytes')
        self.assertEqual((directory / '000000.png').read_bytes(), split)

    def test_frames_that_say_another_color_are_refused_when_they_are_read(self):
        refused = {
            'Display P3 cICP': (b'cICP', bytes((12, 13, 0, 1))), 'PQ cICP': (b'cICP', bytes((9, 16, 0, 1))),
            'BT.709 transfer cICP': (b'cICP', bytes((1, 1, 0, 1))), 'limited range cICP': (b'cICP', bytes((1, 13, 0, 0))),
            'non-RGB matrix cICP': (b'cICP', bytes((2, 2, 1, 1))),
            'unspecified primaries with PQ cICP': (b'cICP', bytes((2, 16, 0, 1))),
            'Display P3 with unspecified transfer cICP': (b'cICP', bytes((12, 2, 0, 1))),
            'unspecified color with limited range cICP': (b'cICP', bytes((2, 2, 0, 0))),
            'unknown sRGB intent': (b'sRGB', b'\4'), 'long sRGB': (b'sRGB', bytes(2)),
            'short cICP': (b'cICP', bytes((1, 13, 0))),
            'linear gAMA': (b'gAMA', numbers(100000)), 'Mac gAMA': (b'gAMA', numbers(55556)),
            'BT.709 gAMA': (b'gAMA', numbers(50994)),
            'gAMA below lower bound': (b'gAMA', numbers(44454)),
            'gAMA above upper bound': (b'gAMA', numbers(46456)),
            'cHRM just outside': (b'cHRM', numbers(31371, 32900, 64000, 33000, 30000, 60000, 15000, 6000)),
            'Display P3 cHRM': (b'cHRM', numbers(31270, 32900, 68000, 32000, 26500, 69000, 15000, 6000)),
            'other white cHRM': (b'cHRM', numbers(34570, 35850, 64000, 33000, 30000, 60000, 15000, 6000)),
            'Display P3 ICC': iccp(icc_profile(*P3_COLORANTS, SRGB_CURVE), b'sRGB IEC61966-2.1'),
            'gamma 2.2 ICC': iccp(icc_profile(*SRGB_COLORANTS, (2.2,))),
            'damaged ICC': (b'iCCP', b'sRGB\0\0' + zlib.compress(b'not a profile')),
            'gray ICC': iccp(icc_profile(*SRGB_COLORANTS, SRGB_CURVE).replace(b'mntrRGB ', b'mntrGRAY')),
            'ICC that does not unpack': (b'iCCP', b'sRGB\0\0not compressed'),
            'HDR mastering': (b'mDCV', bytes(24)), 'HDR light level': (b'cLLI', numbers(10000000, 4000000)),
            'HDR draft mastering': (b'mDCv', bytes(24)),
            'HDR draft light level': (b'cLLi', numbers(10000000, 4000000)),
        }
        for label, color in refused.items():
            # A chunk that says sRGB doesn't outweigh one that says something
            # else: programs differ in which of the two they follow.
            for chunks in ((color,), (SRGB, color)):
                for after_pixels in (False, True):
                    with self.subTest(color=label, count=len(chunks), after_pixels=after_pixels):
                        frames = list(self.plain)
                        frames[2] = tagged(frames[2], *chunks, after_pixels=after_pixels)
                        with self.assertRaisesRegex(
                                ValueError, r'not sRGB at index 2 \(PNG %s chunk\)' % color[0].decode()):
                            video.build_source(self.root, self.write(frames), FPS)

    def test_icc_curve_between_grid_colors_is_checked_on_frame_pixels(self):
        samples = [srgb_sample(121 if 122 <= code <= 127 else code) for code in range(256)]
        curve = b'curv\0\0\0\0' + numbers(len(samples)) + struct.pack('>256H', *samples)
        profile = icc_profile(*SRGB_COLORANTS, curve)
        transform = ImageCms.buildTransform(ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                            ImageCms.createProfile('sRGB'), 'RGB', 'RGB',
                                            renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
        probes = Image.new('RGB', (18**2, 18))
        probes.putdata(list(product(range(0, 256, 15), repeat=3)))
        converted = ImageCms.applyTransform(probes, transform)
        self.assertLessEqual(max(high for _, high in ImageChops.difference(probes, converted).getextrema()), 2)
        pixel = Image.new('RGB', (1, 1), (127, 127, 127))
        self.assertLessEqual(max(ImageCms.applyTransform(pixel, transform).getpixel((0, 0))), 124)

        image = Image.new('RGBA', (16, 130), (120, 120, 120, 255))
        original = plain(image)
        image.putpixel((15, 129), (127, 127, 127, 255))
        changed = plain(image)
        for after_pixels in (False, True):
            with self.subTest(after_pixels=after_pixels):
                names = self.write([tagged(original, iccp(profile), after_pixels=after_pixels)])
                source = video.build_source(self.root, names, FPS)
                frame = tagged(changed, iccp(profile), after_pixels=after_pixels)
                self.write([frame])
                source['frames'][0].update(sha256=hashlib.sha256(frame).hexdigest(), bytes=len(frame))
                request = video.make_request(source)
                message = r'not sRGB at index 0 \(PNG iCCP chunk\)'
                with self.assertRaisesRegex(ValueError, message):
                    video.build_source(self.root, names, FPS)
                with self.assertRaisesRegex(ValueError, message):
                    video._snapshot(request, self.root, None)
                directory = self.root / 'private'
                directory.mkdir(exist_ok=True)
                with self.assertRaisesRegex(ValueError, message):
                    video._snapshot(request, self.root, directory)
                self.assertEqual(list(directory.iterdir()), [])

    def test_icc_declared_intent_is_checked_on_the_grid_and_frame_pixels(self):
        relative = ImageCms.Intent.RELATIVE_COLORIMETRIC
        identity = srgb_lookup(range(256))
        probes = Image.new('RGB', (18**2, 18))
        probes.putdata(list(product(range(0, 256, 15), repeat=3)))
        pixels = Image.new('RGB', (16, 8), (127, 127, 127))
        white = b'XYZ \0\0\0\0' + numbers(63190, 65536, 54061)
        original = plain(pixels)
        names = self.write([original])
        source = video.build_source(self.root, names, FPS)

        def error(profile, colors, intent):
            transform = ImageCms.buildTransform(profile, ImageCms.createProfile('sRGB'), 'RGB', 'RGB',
                                                renderingIntent=intent)
            with ImageCms.applyTransform(colors, transform) as converted:
                return max(high for _, high in ImageChops.difference(colors, converted).getextrema())

        for intent, tag in ((ImageCms.Intent.PERCEPTUAL, b'A2B0'), (ImageCms.Intent.SATURATION, b'A2B2')):
            for comparison, low, high, changed in (('grid', 143, 158, probes), ('pixels', 122, 127, pixels)):
                with self.subTest(intent=intent.name, comparison=comparison):
                    tags = {b'wtpt': white, b'A2B0': identity, b'A2B1': identity, b'A2B2': identity}
                    tags[tag] = srgb_lookup(low - 1 if low <= code <= high else code for code in range(256))
                    profile = icc_display_profile(tags, intent)
                    parsed = ImageCms.ImageCmsProfile(io.BytesIO(profile))
                    self.assertEqual(ImageCms.getDefaultIntent(parsed), intent)
                    for colors in (probes, pixels):
                        self.assertLessEqual(error(parsed, colors, relative), 2)
                        if colors is changed:
                            self.assertGreater(error(parsed, colors, intent), 2)
                        else:
                            self.assertLessEqual(error(parsed, colors, intent), 2)

                    # Only the relative table should be used when it is also the declared intent.
                    self.write([tagged(original, iccp(icc_display_profile(tags, relative)))])
                    video.build_source(self.root, names, FPS)
                    for after_pixels in (False, True):
                        with self.subTest(after_pixels=after_pixels):
                            frame = tagged(original, iccp(profile), after_pixels=after_pixels)
                            self.write([frame])
                            source['frames'][0].update(sha256=hashlib.sha256(frame).hexdigest(), bytes=len(frame))
                            self.assert_rejected_on_read(names, video.make_request(source),
                                                         r'not sRGB at index 0 \(PNG iCCP chunk\)')

    def test_missing_little_cms_only_blocks_icc_frames(self):
        color = iccp(icc_profile(*SRGB_COLORANTS, SRGB_CURVE))
        frames = [tagged(self.plain[0], SRGB), tagged(self.plain[1], color)]
        names = self.write(frames)
        request = video.make_request(video.build_source(self.root, names, FPS))
        message = r'index 1 .*PNG iCCP chunk.*requires Pillow with Little CMS'
        with patch.object(features, 'check_module', return_value=False):
            self.assert_rejected_on_read(names, request, message)
        # Pillow can defer the backend import error until the profile is opened.
        video._srgb_transforms.cache_clear()
        with patch.object(ImageCms, 'ImageCmsProfile', side_effect=ImportError):
            self.assert_rejected_on_read(names, request, message)

    def test_duplicate_icc_chunks_are_refused_before_decoding(self):
        color = iccp(icc_profile(*SRGB_COLORANTS, SRGB_CURVE))
        names = self.write([self.plain[0], tagged(self.plain[1], color)])
        source = video.build_source(self.root, names, FPS)
        for first_after, second_after in ((False, False), (False, True), (True, True)):
            with self.subTest(first_after=first_after, second_after=second_after):
                frame = tagged(self.plain[1], color, after_pixels=first_after)
                frame = tagged(frame, color, after_pixels=second_after)
                (self.root / names[1]).write_bytes(frame)
                source['frames'][1].update(sha256=hashlib.sha256(frame).hexdigest(), bytes=len(frame))
                # Let the first frame decode normally and confirm the reader never decodes the duplicate.
                with patch.object(video, '_image', wraps=video._image) as decode:
                    self.assert_rejected_on_read(names, video.make_request(source), r'index 1.*duplicate PNG iCCP chunk')
                self.assertTrue(all(call.args[0] != frame for call in decode.call_args_list))

    def test_cut_short_icc_header_is_invalid_before_color_conversion(self):
        names = self.write(self.plain)
        source = video.build_source(self.root, names, FPS)
        unnamed = iccp(icc_profile(*SRGB_COLORANTS, SRGB_CURVE), name=b'')[1]
        for after_pixels, payload in product((False, True), (b'', b'name', b'name\0', b'name\0\0', unnamed)):
            with self.subTest(after_pixels=after_pixels, payload=payload):
                frame = tagged(self.plain[1], (b'iCCP', payload), after_pixels=after_pixels)
                (self.root / names[1]).write_bytes(frame)
                source['frames'][1].update(sha256=hashlib.sha256(frame).hexdigest(), bytes=len(frame))
                self.assert_rejected_on_read(names, video.make_request(source), 'invalid or unsafe PNG frame')

    def test_a_profile_is_unpacked_with_care(self):
        profile = icc_profile(*SRGB_COLORANTS, SRGB_CURVE)
        names = self.write([tagged(self.plain[0], iccp(profile))])
        video.build_source(self.root, names, FPS)
        for color in (iccp(profile + bytes(video.MAX_ICC_BYTES)),
                      (b'iCCP', b'name\0\1' + zlib.compress(profile))):
            with self.assertRaisesRegex(ValueError, r'not sRGB at index 0 \(PNG iCCP chunk\)'):
                video.build_source(self.root, self.write([tagged(self.plain[0], color)]), FPS)

    def test_oversized_icc_names_the_frame_and_chunk_when_read(self):
        profile = icc_profile(*SRGB_COLORANTS, SRGB_CURVE)
        color = iccp(profile.ljust(1024**2 + 1, b'\0'))
        names = self.write(self.plain)
        source = video.build_source(self.root, names, FPS)
        for after_pixels in (False, True):
            with self.subTest(after_pixels=after_pixels):
                frame = tagged(self.plain[1], color, after_pixels=after_pixels)
                (self.root / names[1]).write_bytes(frame)
                source['frames'][1].update(sha256=hashlib.sha256(frame).hexdigest(), bytes=len(frame))
                message = r'not sRGB at index 1 \(PNG iCCP chunk\)'
                with self.assertRaisesRegex(ValueError, message):
                    video.build_source(self.root, names, FPS)
                with self.assertRaisesRegex(ValueError, message):
                    video._snapshot(video.make_request(source), self.root, None)

    def test_a_request_made_before_this_rule_is_refused_before_encoding(self):
        frames = list(self.plain)
        frames[1] = tagged(frames[1], (b'cICP', bytes((9, 16, 0, 1))))
        source = video.build_source(self.root, self.write(self.plain), FPS)
        self.write(frames)
        source['frames'][1].update(sha256=hashlib.sha256(frames[1]).hexdigest(), bytes=len(frames[1]))
        with self.assertRaisesRegex(ValueError, 'not sRGB at index 1'):
            video._snapshot(video.make_request(source), self.root, None)


if __name__ == '__main__':
    unittest.main()
