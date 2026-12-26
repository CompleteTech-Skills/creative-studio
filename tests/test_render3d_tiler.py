"""Tile planning, checkpoints and stitching; Blender runs only in the opt-in class."""
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock
import zlib

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import render3d_tiler as tiler
from lookdev_textures import Limits, _exr, _png16
from render3d_contracts import Render3DError
from rig_errors import object_hash

SOURCE = hashlib.sha256(b'scene').hexdigest()
FORMATS = [(kind, depth, alpha) for kind, depths in (('png', (8, 16)), ('exr', (16, 32)))
           for depth in depths for alpha in ('opaque', 'straight')]


def settings(size=(256, 256), kind='png', depth=8, alpha='opaque', **changes):
    value = dict(engine='cycles', device_policy='cpu', device=None, allow_cpu_fallback=False,
        resolution=list(size), samples=4, seed=17, denoise=False,
        output=dict(format=kind, bit_depth=depth, passes=['combined'], alpha=alpha,
                    color_space='srgb' if kind == 'png' else 'linear'),
        exposure=0, view_transform='standard', resources=dict(memory_bytes=1024**3,
        storage_bytes=1024**3, timeout_seconds=60, workers=1, max_frames=1))
    return {**value, **changes}


def synthetic(plan):
    """Gradient, checkerboard and per-pixel detail, in the plan's own sample units."""
    (width, height), output = plan['settings']['resolution'], plan['settings']['output']
    y, x = np.mgrid[:height, :width]
    planes = [x / (width - 1), (x // 8 + y // 8) % 2, (x * 7 + y * 13) % 251 / 250, 0.25 + 0.5 * y / (height - 1)]
    image = np.stack(planes[:4 if output['alpha'] == 'straight' else 3], axis=-1)
    if output['format'] == 'png':
        return np.rint(image * (2**output['bit_depth'] - 1)).astype(np.float32)
    # Linear renders exceed one; the half-float grid is what a 16-bit file stores.
    return (image * 40).astype(np.float16 if output['bit_depth'] == 16 else np.float32).astype(np.float32)


def write_image(path, pixels, output):
    size = (pixels.shape[1], pixels.shape[0])
    with open(path, 'wb') as stream:
        write = tiler._write_png if output['format'] == 'png' else tiler._write_exr
        write(stream, [pixels], size, pixels.shape[2], output['bit_depth'])


def crop(image, tile):
    x0, y0, x1, y1 = tile['region']
    return image[y0:y1, x0:x1]


def renderer(image, calls=None, stop_after=None):
    def render(plan, index, path):
        if stop_after is not None and len(calls) == stop_after:
            raise KeyboardInterrupt
        if calls is not None:
            calls.append(index)
        write_image(path, crop(image, plan['tiles'][index]), plan['settings']['output'])
    return render


def read_image(path, output):
    """Decode with readers other than the tiler's own PNG path."""
    data = Path(path).read_bytes()
    if output['format'] == 'exr':
        pixels, channels, depth = _exr(data, Limits())
        assert depth == output['bit_depth']
        return pixels[:, :, :channels]
    if output['bit_depth'] == 8:
        return np.asarray(Image.open(io.BytesIO(data))).astype(np.float32)
    pixels, channels = _png16(data, Limits())
    return np.rint(pixels[:, :, :channels] * 65535)


class TileCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def plan(self, grid=(2, 2), overlap=16, *, frame=1, **changes):
        return tiler.tile_plan(settings(**changes), SOURCE, list(grid), overlap, frame=frame)

    def rejects(self, category, call, *args, **kwargs):
        with self.assertRaises(Render3DError) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.report['category'], category, caught.exception.report)
        return caught.exception.report

    def rendered(self, plan, image, name='work'):
        work = self.root / name
        tiler.render_tiles(work, plan, renderer(image))
        return work


class Planning(TileCase):
    def test_tiles_cover_every_pixel_once_and_overlap_on_inner_edges_only(self):
        plan = self.plan((3, 2), 10, size=(257, 131))
        self.assertEqual([(t['index'], t['row'], t['column']) for t in plan['tiles']],
                         [(0, 0, 0), (1, 0, 1), (2, 0, 2), (3, 1, 0), (4, 1, 1), (5, 1, 2)])
        covered = np.zeros((131, 257), int)
        for tile in plan['tiles']:
            left, top, right, bottom = tile['core']
            covered[top:bottom, left:right] += 1
            self.assertEqual(tile['region'], [max(0, left - 10) if left else 0, max(0, top - 10) if top else 0,
                                              min(257, right + 10), min(131, bottom + 10)])
        self.assertTrue((covered == 1).all())

    def test_borders_select_exact_pixels_after_blender_float_truncation(self):
        single = lambda value: struct.unpack('<f', struct.pack('<f', value))[0]
        select = lambda value, size: int(single(single(value) * size))
        wrong = 0
        for size in (*range(2, 260), 1080, 1366, 1920, 2160, 3840, 4320, 7680, 16383, 16384):
            for edge in {*range(0, size + 1, max(1, size // 97)), size}:
                low, high = tiler._border(edge, size, size)
                self.assertEqual((select(low, size), select(high, size)), (edge, size))
                wrong += select(edge / size, size) != edge
        self.assertGreater(wrong, 0, 'The plain ratio should show why the offset exists.')
        border = self.plan((1, 2), 0, size=(64, 100))['tiles'][0]['border']
        self.assertEqual((border['min_x'], border['max_x'], border['max_y']), (0, 1, 1))
        self.assertEqual(select(border['min_y'], 100), 50)  # The top tile is Blender's upper half.

    def test_rejects_what_tiles_cannot_reproduce(self):
        exr = dict(kind='exr', depth=16)
        for category, grid, overlap, changes in (
                ('unsupported-feature', (2, 2), 16, dict(engine='eevee')),
                ('unsupported-feature', (2, 2), 16, dict(exr, exposure=1)),
                ('invalid-input', (2, 2), 0, dict(denoise=True)),
                ('invalid-input', (4, 4), 33, {}),
                ('invalid-input', (4, 1), 0, dict(size=(3, 64))),
                ('invalid-input', (1, 1), 0, dict(size=(4001, 4000))),
                ('invalid-input', (64, 1), 0, dict(size=(16384, 16384))),
                ('invalid-input', (64, 64), 0, dict(size=(4096, 4096))),
                ('invalid-input', (0, 2), 0, {}), ('invalid-input', (2.0, 2), 0, {}),
                ('invalid-input', (2, 2), -1, {}), ('invalid-input', (2, 2), True, {}),
                ('invalid-input', (2, 2), 0, dict(samples=0))):
            with self.subTest(grid=grid, overlap=overlap, changes=changes):
                self.rejects(category, self.plan, grid, overlap, **changes)
        value = settings(**exr)
        value['output']['passes'] = ['combined', 'depth']
        self.rejects('unsupported-feature', tiler.tile_plan, value, SOURCE, [2, 2], 16)
        self.rejects('invalid-input', tiler.tile_plan, settings(), 'not-a-digest', [2, 2], 16)
        self.assertEqual(len(self.plan((2, 2), 64)['tiles']), 4)  # Exactly twice the overlap is allowed.
        self.plan((1, 1), 0, denoise=True)

    def test_altered_plans_are_rejected_even_with_a_new_digest(self):
        for change in (lambda p: p['tiles'][0].update(region=[0, 0, 256, 256]),
                       lambda p: p['tiles'][1]['border'].update(min_x=0),
                       lambda p: p['tiles'][0].update(path='../outside.png'),
                       lambda p: p['tiles'].pop(), lambda p: p.update(overlap_px=8),
                       lambda p: p.update(extra=1), lambda p: p.update(schema_version=2)):
            plan = self.plan()
            change(plan)
            plan['plan_sha256'] = object_hash({k: v for k, v in plan.items() if k != 'plan_sha256'})
            self.rejects('invalid-input', tiler.validate_plan, plan)
        plan = self.plan()
        plan['frame'] = 2
        self.rejects('invalid-input', tiler.validate_plan, plan)

    def test_published_schemas_and_extensions(self):
        from jsonschema import Draft202012Validator
        for name, schema in tiler.schemas().items():
            Draft202012Validator.check_schema(schema)
            self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
        extension = [dict(namespace='studio.note', payload=dict(path='note.json', sha256=SOURCE, bytes=5))]
        plan = tiler.tile_plan(settings(), SOURCE, [2, 2], 16, extensions=extension)
        self.assertEqual(plan['extensions'], extension)
        self.assertNotEqual(plan['plan_sha256'], self.plan()['plan_sha256'])


class Stitching(TileCase):
    def test_overlapped_tiles_reproduce_the_image_exactly(self):
        """Issue #775, criterion 1, in every supported format plus an uneven split."""
        cases = [((256, 256), (2, 2), 16, *item) for item in FORMATS]
        cases += [((257, 131), (3, 2), 21, 'exr', 32, 'straight'), ((257, 131), (4, 3), 0, 'png', 16, 'straight'),
                  ((40, 700), (1, 3), 50, 'png', 8, 'opaque'), ((1, 33), (1, 1), 0, 'exr', 16, 'opaque')]
        for number, (size, grid, overlap, kind, depth, alpha) in enumerate(cases):
            with self.subTest(size=size, grid=grid, kind=kind, depth=depth, alpha=alpha):
                plan = self.plan(grid, overlap, size=size, kind=kind, depth=depth, alpha=alpha)
                if min(size) > 1:
                    image = synthetic(plan)
                else:
                    image = np.arange(99, dtype=np.float32).reshape(33, 1, 3)
                work = self.rendered(plan, image, str(number))
                output = self.root / f'{number}.{kind}'
                result = tiler.stitch(work, output)
                actual = read_image(output, plan['settings']['output'])
                self.assertEqual(actual.shape, image.shape)
                self.assertEqual(float(np.abs(actual - image).max()), 0)
                self.assertEqual(result['sha256'], hashlib.sha256(output.read_bytes()).hexdigest())

    def test_disagreeing_tiles_fade_smoothly_and_only_inside_the_overlap(self):
        plan = self.plan((2, 2), 16, size=(128, 96), kind='exr', depth=32)
        work = self.root / 'work'
        levels = (0, 1, 0, 1)

        def render(plan, index, path):
            x0, y0, x1, y1 = plan['tiles'][index]['region']
            write_image(path, np.full((y1 - y0, x1 - x0, 3), levels[index], np.float32), plan['settings']['output'])
        tiler.render_tiles(work, plan, render)
        tiler.stitch(work, self.root / 'out.exr')
        row = read_image(self.root / 'out.exr', plan['settings']['output'])[:, :, 0]
        self.assertTrue((row == row[:1]).all())
        row = row[0]
        self.assertTrue((row[:48] == 0).all() and (row[80:] == 1).all())
        steps = np.diff(row[47:81])
        self.assertTrue((steps > 0).all() and steps.max() < 0.05, steps)
        np.testing.assert_allclose(row[48:80] + row[48:80][::-1], 1, atol=1e-6)

    def test_vertical_fade_and_corner_stay_between_the_tiles(self):
        plan = self.plan((2, 2), 8, size=(64, 64), kind='exr', depth=32)
        levels = (1, 2, 4, 8)
        read = lambda index: np.full((*(np.subtract(plan['tiles'][index]['region'][2:],
                                                    plan['tiles'][index]['region'][:2])[::-1]), 3), levels[index], np.float32)
        image = np.concatenate(list(tiler._bands(plan, read)))[:, :, 0]
        self.assertEqual([image[0, 0], image[0, 63], image[63, 0], image[63, 63]], [1, 2, 4, 8])
        self.assertTrue((np.diff(image, axis=0) >= 0).all() and (np.diff(image, axis=1) >= 0).all())
        self.assertAlmostEqual(float(image[31:33, 31:33].mean()), 3.75, places=5)

    def test_transparent_pixels_do_not_tint_a_straight_alpha_blend(self):
        clear, red = np.zeros((1, 1, 4), np.float32), np.array([[[255, 0, 0, 255]]], np.float32)
        half = np.full((1, 1, 1), 0.5)
        np.testing.assert_allclose(tiler._blend(clear, red, half, True)[0, 0], [255, 0, 0, 127.5])
        np.testing.assert_allclose(tiler._blend(clear, red, half, False)[0, 0], [127.5, 0, 0, 127.5])
        self.assertTrue(np.isfinite(tiler._blend(clear, clear, half, True)).all())

    def test_refuses_missing_tiles_existing_files_and_wrong_formats(self):
        plan = self.plan()
        image, output = synthetic(plan), self.root / 'out.png'
        work, calls = self.root / 'work', []
        with self.assertRaises(KeyboardInterrupt):
            tiler.render_tiles(work, plan, renderer(image, calls, stop_after=3))
        self.assertIn('3', self.rejects('incomplete-output', tiler.stitch, work, output)['message'])
        tiler.render_tiles(work, plan, renderer(image))
        self.rejects('invalid-input', tiler.stitch, work, self.root / 'out.exr')
        output.write_bytes(b'mine')
        with mock.patch.object(tiler, '_write_png', side_effect=AssertionError('blended for nothing')):
            self.rejects('ownership', tiler.stitch, work, output)
        self.assertEqual(output.read_bytes(), b'mine')
        # A file that appears during the blend is not replaced either.
        output.unlink()
        original = tiler._write_png

        def racing(*args):
            original(*args)
            output.write_bytes(b'mine')
        with mock.patch.object(tiler, '_write_png', racing):
            self.rejects('ownership', tiler.stitch, work, output)
        self.assertEqual(output.read_bytes(), b'mine')
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ['out.png', 'work'])


class Checkpoints(TileCase):
    def setUp(self):
        super().setUp()
        self.tiles = self.plan()
        self.image = synthetic(self.tiles)
        self.work = self.root / 'work'

    def test_resume_renders_only_unfinished_tiles(self):
        """Issue #775, criterion 2: interrupt after two of four tiles, then resume."""
        calls = []
        with self.assertRaises(KeyboardInterrupt):
            tiler.render_tiles(self.work, self.tiles, renderer(self.image, calls, stop_after=2))
        self.assertEqual(calls, [0, 1])
        self.assertEqual(tiler.status(self.work)['pending'], [2, 3])
        kept = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in (self.work / 'tiles').iterdir()}
        calls = []
        result = tiler.render_tiles(self.work, self.tiles, renderer(self.image, calls))
        self.assertEqual((calls, result['rendered'], result['reused']), ([2, 3], [2, 3], [0, 1]))
        for name, before in kept.items():
            path = self.work / 'tiles' / name
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)
        calls = []
        tiler.render_tiles(self.work, self.tiles, renderer(self.image, calls))
        self.assertEqual(calls, [])
        self.assertEqual(sorted(p.name for p in self.work.iterdir()), ['plan.json', 'tiles'])

    def test_crash_between_image_and_receipt_leaves_the_tile_pending(self):
        original = tiler.atomic_json

        def crash(path, value):
            if 'tile-0001' in str(path):
                raise KeyboardInterrupt
            original(path, value)
        with mock.patch.object(tiler, 'atomic_json', crash), self.assertRaises(KeyboardInterrupt):
            tiler.render_tiles(self.work, self.tiles, renderer(self.image))
        self.assertTrue((self.work / 'tiles/tile-0001.png').exists())
        self.assertEqual(tiler.status(self.work)['pending'], [1, 2, 3])

    def test_damaged_swapped_or_foreign_tiles_are_rendered_again(self):
        def damage(name, change):
            path = self.work / 'tiles' / name
            path.write_bytes(change(path.read_bytes()))
        receipt = lambda **changes: lambda data: json.dumps({**json.loads(data), **changes}).encode()
        for change in (lambda: damage('tile-0002.png', lambda data: data[:-20] + b'x' + data[-19:]),
                       lambda: damage('tile-0002.png', lambda data: b''),
                       lambda: (self.work / 'tiles/tile-0002.png').unlink(),
                       lambda: damage('tile-0002.json', lambda data: b'{'),
                       lambda: damage('tile-0002.json', receipt(plan_sha256='0' * 64)),
                       lambda: damage('tile-0002.json', receipt(index=1)),
                       lambda: damage('tile-0002.json', receipt(note='x')),
                       lambda: damage('tile-0002.json', lambda _: (self.work / 'tiles/tile-0001.json').read_bytes())):
            tiler.render_tiles(self.work, self.tiles, renderer(self.image))
            change()
            state = tiler.status(self.work)
            self.assertEqual((state['complete'], state['pending'], state['damaged']), ([0, 1, 3], [2], [2]))
            self.rejects('incomplete-output', tiler.stitch, self.work, self.root / 'out.png')
        calls = []
        tiler.render_tiles(self.work, self.tiles, renderer(self.image, calls))
        self.assertEqual(calls, [2])

    def test_a_different_plan_never_reuses_the_directory(self):
        tiler.render_tiles(self.work, self.tiles, renderer(self.image))
        for other in (self.plan(seed=18), self.plan(frame=2), self.plan(overlap=8),
                      tiler.tile_plan(settings(), '1' * 64, [2, 2], 16)):
            self.rejects('stale-cache', tiler.open_work, self.work, other)
        self.assertEqual(tiler.open_work(self.work), self.tiles)
        self.rejects('invalid-input', tiler.open_work, self.root / 'absent')

    @unittest.skipIf(os.name == 'nt', 'Creating symbolic links needs extra rights on Windows.')
    def test_links_inside_the_work_directory_are_refused(self):
        tiler.open_work(self.work, self.tiles)
        outside = self.root / 'outside'
        outside.mkdir()
        (self.work / 'tiles').rmdir()
        (self.work / 'tiles').symlink_to(outside, target_is_directory=True)
        self.rejects('invalid-input', tiler.render_tiles, self.work, self.tiles, renderer(self.image))
        self.assertEqual(list(outside.iterdir()), [])
        # A link on the way to the work directory itself is ordinary.
        (self.root / 'alias').symlink_to(self.root, target_is_directory=True)
        tiler.render_tiles(self.root / 'alias/other', self.tiles, renderer(self.image))
        self.assertEqual(tiler.status(self.root / 'other')['pending'], [])


class HostileTiles(TileCase):
    """Every rejected image must leave its tile pending."""

    def attempt(self, plan, payload, category='corrupt-output'):
        work = self.root / object_hash(plan)
        tiler.open_work(work, plan)
        image = self.root / ('tile.' + plan['settings']['output']['format'])
        image.write_bytes(payload)
        report = self.rejects(category, tiler.checkpoint, work, 0, image)
        self.assertEqual(tiler.status(work)['pending'], [0, 1, 2, 3])
        self.assertEqual(list((work / 'tiles').iterdir()), [])
        return report

    def encoded(self, plan, pixels=None, **changes):
        path = self.root / 'good'
        pixels = crop(synthetic(plan), plan['tiles'][0]) if pixels is None else pixels
        write_image(path, pixels, {**plan['settings']['output'], **changes})
        return path.read_bytes()

    def test_png(self):
        for depth in (8, 16):
            plan = self.plan(depth=depth, alpha='straight')
            pixels = crop(synthetic(plan), plan['tiles'][0])
            good = self.encoded(plan)
            bomb = good[:16] + struct.pack('>II', 16384, 16384) + good[24:]
            cases = dict(empty=b'', text=b'not an image', short=good[:20], truncated=good[:-30], trailing=good + b'x',
                         checksum=good[:-20] + bytes([good[-20] ^ 1]) + good[-19:], bomb=bomb,
                         small=self.encoded(plan, pixels[1:]), swapped=self.encoded(plan, pixels.transpose(1, 0, 2)[:, 1:]),
                         channels=self.encoded(plan, pixels[:, :, :3]), depth=self.encoded(plan, bit_depth=24 - depth))
            jpeg = io.BytesIO()
            Image.new('RGB', (144, 144)).save(jpeg, 'JPEG')
            for name, payload in {**cases, 'jpeg': jpeg.getvalue()}.items():
                with self.subTest(depth=depth, name=name):
                    self.attempt(plan, payload)

    def test_exr(self):
        plan = self.plan(kind='exr', depth=32)
        pixels, good = crop(synthetic(plan), plan['tiles'][0]), self.encoded(plan)
        window = good.index(b'box2i\0') + 10
        infinite, undefined = pixels.copy(), pixels.copy()
        infinite[5, 5, 1], undefined[9, 9, 0] = np.inf, np.nan
        cases = dict(empty=b'', short=good[:9], truncated=good[:-9], trailing=good + b'x',
                     bomb=good[:window] + struct.pack('<4i', 0, 0, 16383, 16383) + good[window + 16:],
                     larger=good[:window] + struct.pack('<4i', 0, 0, 2999, 2999) + good[window + 16:],
                     overflow=good[:window] + struct.pack('<4i', -2**31, -2**31, 2**31 - 1, 2**31 - 1) + good[window + 16:],
                     tiled=good[:4] + struct.pack('<I', 0x202) + good[8:], deep=good[:4] + struct.pack('<I', 0x802) + good[8:],
                     small=self.encoded(plan, pixels[1:]), channels=self.encoded(plan, pixels[:, :, [0, 1, 2, 2]]),
                     depth=self.encoded(plan, bit_depth=16), infinite=self.encoded(plan, infinite),
                     undefined=self.encoded(plan, undefined), png=self.encoded(self.plan()))
        for name, payload in cases.items():
            with self.subTest(name=name):
                message = self.attempt(plan, payload)['message']
                if name in ('bomb', 'larger', 'overflow'):  # Refused from the header, before any allocation.
                    self.assertRegex(message, 'budget|dimensions')

    def test_random_damage_never_escapes_the_error_contract(self):
        rng = np.random.default_rng(775)
        for kind, depth in (('png', 8), ('png', 16), ('exr', 16), ('exr', 32)):
            plan = self.plan((2, 2), 4, size=(32, 32), kind=kind, depth=depth)
            good = self.encoded(plan)
            for _ in range(150):
                data = bytearray(good)
                for position in rng.integers(0, len(data), rng.integers(1, 5)):
                    data[position] = rng.integers(256)
                data = data[:rng.integers(1, len(data) + 1)] if rng.random() < 0.3 else data
                try:
                    pixels = tiler._decode(plan, 0, bytes(data))
                except Render3DError:
                    continue
                self.assertEqual(pixels.shape, (20, 20, 3))

    def test_oversized_unreadable_and_unknown_inputs(self):
        plan = self.plan()
        with mock.patch.object(tiler, 'MAX_FILE_BYTES', 100):
            self.attempt(plan, bytes(101))
        work = self.root / 'work'
        tiler.open_work(work, plan)
        self.rejects('missing-asset', tiler.checkpoint, work, 0, self.root / 'absent.png')
        for index in (-1, 4, True, 1.0):
            self.rejects('invalid-input', tiler.checkpoint, work, index, self.root / 'absent.png')

    def test_filtered_16_bit_png_matches_the_reference_decoder(self):
        """Blender mixes all PNG row filters; this file uses each of them."""
        plan = self.plan((2, 2), 4, size=(32, 32), depth=16, alpha='straight')
        raw = np.random.default_rng(1).integers(0, 65536, (20, 20, 4)).astype('>u2')
        rows = raw.view(np.uint8).reshape(20, -1).astype(int)
        body = b''
        for y, row in enumerate(rows):
            above = rows[y - 1] if y else np.zeros_like(row)
            left, corner = (np.concatenate((np.zeros(8, int), line[:-8])) for line in (row, above))
            estimate = left + above - corner
            a, b, c = (abs(estimate - other) for other in (left, above, corner))
            paeth = np.where((a <= b) & (a <= c), left, np.where(b <= c, above, corner))
            guess = (0, left, above, (left + above) // 2, paeth)[y % 5]
            body += bytes([y % 5]) + ((row - guess) % 256).astype(np.uint8).tobytes()
        chunk = lambda kind, data: struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
        data = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 20, 20, 16, 6, 0, 0, 0))
                + chunk(b'IDAT', zlib.compress(body)) + chunk(b'IEND', b''))
        np.testing.assert_array_equal(tiler._decode(plan, 0, data), raw)
        np.testing.assert_array_equal(np.rint(_png16(data, Limits())[0] * 65535), raw)

    def test_long_exr_attribute_names_are_read(self):
        """Cycles writes such names, which sets the EXR long-name flag."""
        plan = self.plan((2, 2), 4, size=(32, 32), kind='exr', depth=16)
        good = self.encoded(plan)
        extra = b'cycles.ViewLayer.total_render_time\0string\0' + struct.pack('<I', 4) + b'1.00'
        # The block offsets move with the longer header.
        table = good.index(b'screenWindowWidth\0float\0') + 24 + 8 + 1
        offsets = struct.unpack_from('<2Q', good, table)
        data = (good[:4] + struct.pack('<I', 0x402) + extra + good[8:table]
                + struct.pack('<2Q', *(o + len(extra) for o in offsets)) + good[table + 16:])
        np.testing.assert_array_equal(tiler._decode(plan, 0, data), crop(synthetic(plan), plan['tiles'][0]))


class Commands(TileCase):
    def run_cli(self, *args):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/render3d_tiler.py'), *map(str, args)],
                                capture_output=True, text=True, timeout=120)
        return result.returncode, json.loads(result.stdout if result.returncode == 0 else result.stderr)

    def test_plan_checkpoint_status_and_stitch(self):
        (self.root / 'settings.json').write_text(json.dumps(settings((64, 48))), encoding='utf-8')
        (self.root / 'scene.blend').write_bytes(b'scene')
        work, output = self.root / 'work', self.root / 'out.png'
        create = ('plan', '--settings', self.root / 'settings.json', '--source', self.root / 'scene.blend',
                  '--grid', '2x1', '--overlap', 8, '--work', work)
        self.assertEqual(self.run_cli(*create)[1]['pending'], [0, 1])
        plan = tiler.open_work(work)
        self.assertEqual(plan['source_sha256'], SOURCE)
        image = synthetic(plan)
        for tile in plan['tiles']:
            write_image(self.root / 'tile.png', crop(image, tile), plan['settings']['output'])
            code, value = self.run_cli('checkpoint', '--work', work, '--index', tile['index'], '--image', self.root / 'tile.png')
            self.assertEqual((code, value['ok'], value['index']), (0, True, tile['index']))
        self.assertEqual(self.run_cli('status', '--work', work)[1]['complete'], [0, 1])
        code, value = self.run_cli('stitch', '--work', work, '--output', output)
        self.assertEqual((code, value['resolution']), (0, [64, 48]))
        np.testing.assert_array_equal(read_image(output, plan['settings']['output']), image)
        code, value = self.run_cli('stitch', '--work', work, '--output', output)
        self.assertEqual((code, value['ok'], value['error']['category']), (2, False, 'ownership'))
        (self.root / 'scene.blend').write_bytes(b'edited')
        code, value = self.run_cli(*create)
        self.assertEqual((code, value['error']['category']), (2, 'stale-cache'))


class BlenderSettings(TileCase):
    def scene(self, **render):
        return SimpleNamespace(use_nodes=False, sequence_editor=None, view_settings=SimpleNamespace(),
            cycles=SimpleNamespace(use_adaptive_sampling=True, time_limit=5), frame_set=mock.Mock(),
            render=SimpleNamespace(**{**dict(use_compositing=True, use_sequencer=True, use_multiview=False,
                                             dither_intensity=1, image_settings=SimpleNamespace()), **render}))

    def test_job_reaches_the_scene(self):
        plan = self.plan(frame=7, alpha='straight', depth=16, view_transform='agx', exposure=0.5)
        scene = self.scene()
        tiler.apply_tile(scene, plan, 3)
        scene.frame_set.assert_called_once_with(7)
        render, border = scene.render, plan['tiles'][3]['border']
        self.assertEqual({k: getattr(render, 'border_' + k) for k in border}, border)
        self.assertTrue(render.use_border and render.use_crop_to_border and render.film_transparent)
        self.assertEqual((render.resolution_x, render.resolution_y, render.resolution_percentage), (256, 256, 100))
        self.assertEqual(vars(render.image_settings), dict(file_format='PNG', color_mode='RGBA', color_depth='16'))
        self.assertEqual((scene.view_settings.view_transform, scene.view_settings.exposure), ('AgX', 0.5))
        self.assertEqual(vars(scene.cycles), dict(device='CPU', samples=4, seed=17, use_animated_seed=False,
                                                  use_adaptive_sampling=False, time_limit=0, use_denoising=False))
        self.assertEqual((render.dither_intensity, render.use_stamp), (0, False))

    def test_refuses_whole_frame_effects_missing_gpus_and_altered_jobs(self):
        composited, edited = self.scene(), self.scene()
        composited.use_nodes = True
        edited.sequence_editor = SimpleNamespace(strips=['strip'])
        for scene in (composited, edited, self.scene(use_multiview=True)):
            self.rejects('unsupported-feature', tiler.apply_tile, scene, self.plan(), 0)
        altered = self.plan()
        altered['settings']['samples'] = 9
        self.rejects('invalid-input', tiler.apply_tile, self.scene(), altered, 0)
        for index in (4, -1, True):
            self.rejects('invalid-input', tiler.apply_tile, self.scene(), self.plan(), index)

        def bpy(kind, *devices):
            module = ModuleType('bpy')
            preferences = SimpleNamespace(compute_device_type=kind, devices=[SimpleNamespace(type=t, use=u) for t, u in devices])
            module.context = SimpleNamespace(preferences=SimpleNamespace(addons=dict(cycles=SimpleNamespace(preferences=preferences))))
            return mock.patch.dict(sys.modules, bpy=module)
        plan = self.plan(device_policy='gpu-required')
        for state in (('NONE', ('OPTIX', True)), ('OPTIX', ('OPTIX', False), ('CPU', True))):
            with bpy(*state):
                self.rejects('device-initialization', tiler.apply_tile, self.scene(), plan, 0)
        with bpy('OPTIX', ('OPTIX', True)):
            scene = self.scene()
            tiler.apply_tile(scene, plan, 0)
            self.assertEqual(scene.cycles.device, 'GPU')


@unittest.skipUnless(os.environ.get('HATCH_RENDER3D_TILER_BLENDER_TEST') == '1',
                     'Enable HATCH_RENDER3D_TILER_BLENDER_TEST=1 for actual Blender rendering.')
class BlenderRenders(TileCase):
    def test_tiled_renders_match_whole_frames(self):
        blender = os.environ.get('HATCH_BLENDER')
        self.assertTrue(blender and Path(blender).is_file(), 'Set HATCH_BLENDER to Blender 4.5 LTS.')
        # 181 x 107 is a size where the plain border ratio selects wrong pixels.
        cases = {f'{kind}{depth}-{alpha}': dict(kind=kind, depth=depth, alpha=alpha) for kind, depth, alpha in FORMATS}
        cases['denoised'] = dict(kind='exr', depth=32, alpha='opaque', denoise=True)
        plans = {}
        for name, changes in cases.items():
            for grid in ((1, 1), (3, 2)):
                plans[f'{name}-{grid[0]}'] = self.plan(grid, 0 if grid == (1, 1) else 16, size=(181, 107), **changes)
        job = self.root / 'job.json'
        job.write_text(json.dumps(dict(scripts=str(ROOT / 'scripts'), destination=str(self.root / 'raw'), plans=plans)),
                       encoding='utf-8')
        result = subprocess.run([blender, '--background', '--factory-startup', '--disable-autoexec',
            '--python-exit-code', '1', '--python', str(ROOT / 'tests/fixtures/render3d_tiler_probe.py'), '--', str(job)],
            capture_output=True, text=True, timeout=900)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-2000:])
        for name, changes in cases.items():
            with self.subTest(name=name):
                images = []
                for key in (f'{name}-1', f'{name}-3'):
                    plan, suffix = plans[key], changes['kind']
                    for tile in plan['tiles']:
                        tiler.open_work(self.root / key, plan)
                        tiler.checkpoint(self.root / key, tile['index'], self.root / 'raw' / key / Path(tile['path']).name)
                    tiler.stitch(self.root / key, self.root / f'{key}.{suffix}')
                    images.append(read_image(self.root / f'{key}.{suffix}', plan['settings']['output']))
                whole, tiled = images
                self.assertGreater(float(whole[:, :, :3].std()), 0)
                error = float(np.abs(whole - tiled).max())
                if name == 'denoised':
                    # The denoiser sees each tile separately, so only closeness can be expected.
                    self.assertLess(error, 0.1 * float(whole.max()))
                else:
                    self.assertEqual(error, 0)


if __name__ == '__main__':
    unittest.main()
