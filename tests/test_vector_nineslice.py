"""Offline nine-slice packing and pixel/metadata checks."""
from contextlib import contextmanager
import errno
import io
import json
import os
import struct
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
import zlib
from unittest import mock

from PIL import Image, ImageCms
from PIL.PngImagePlugin import PngInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import vector_nineslice as ns


def chunk(kind, data):
    return (struct.pack('>I', len(data)) + kind + data
            + struct.pack('>I', zlib.crc32(kind + data)))


def frame():
    # Asymmetric rounded corners with a repeated center strip on both axes.
    im = Image.new('RGBA', (13, 11))
    px = im.load()
    for y in range(11):
        for x in range(13):
            xx = x if x < 4 else 4 if x < 8 else x - 3
            yy = y if y < 3 else 3 if y < 7 else y - 3
            if (xx < 2 and yy < 2 and xx + yy < 2) or (xx > 6 and yy > 5 and xx + yy > 12):
                px[x, y] = (0, 0, 0, 0)
            else:
                px[x, y] = (xx * 22, yy * 29, (xx * 17 + yy * 11) % 256, 255)
    return im


def gray_profile():
    # Minimal grayscale display profile with a D50 white point and gamma 2.2.
    white = struct.pack('>3i', 63190, 65536, 54061)
    tags = [(b'wtpt', b'XYZ \0\0\0\0' + white),
            (b'kTRC', b'curv\0\0\0\0' + struct.pack('>IH', 1, 563))]
    table, body = b'', b''
    for name, value in tags:
        table += name + struct.pack('>II', 132 + 12 * len(tags) + len(body), len(value))
        body += value + bytes(-len(value) % 4)
    header = (struct.pack('>I', 132 + len(table) + len(body)) + bytes(4)
              + bytes((2, 16, 0, 0)) + b'mntrGRAYXYZ ' + bytes(12) + b'acsp'
              + bytes(28) + white + bytes(48))
    return header + struct.pack('>I', len(tags)) + table + body


class NineSliceCliTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = root / 'panel.png'
        frame().save(self.source)
        self.out = root / 'pack'

    def pack(self, *options, status=0):
        cli = Path(__file__).resolve().parents[1] / 'scripts/vector_rig2d.py'
        result = subprocess.run([sys.executable, cli, 'pack-nineslice', '--input', self.source,
                                 '--destination', self.out, *options], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, status, result.stderr)
        self.assertEqual(result.stdout if status else result.stderr, '')
        self.assertNotIn(str(self.out.parent), result.stderr)
        report = json.loads(result.stderr if status else result.stdout)
        self.assertEqual(report['ok'], status == 0)
        return report['error'] if status else report['metadata']

    def test_detect_and_publish_new_bundle_only(self):
        meta = self.pack()
        self.assertEqual(meta, json.loads((self.out / 'metadata.json').read_text()))
        self.assertEqual(meta['margins'], dict(left=4, top=3, right=5, bottom=4))
        self.assertEqual(meta['css']['border_image_slice'], [3, 5, 4, 4])
        self.assertEqual(meta['godot4']['texture_margin'], meta['margins'])
        self.assertEqual(meta['ninepatch']['stretch'], meta['margins'])
        self.assertEqual({p.name for p in self.out.iterdir()},
                         {'frame.png', 'frame.9.png', 'metadata.json', 'preview-200x80.png', 'preview-420x160.png'})
        target = self.out / 'frame.png'
        target.write_bytes(b'keep')
        self.assertIn('destination', self.pack(status=2)['message'].lower())
        self.assertEqual(target.read_bytes(), b'keep')

    def test_svg_needs_explicit_margins_for_uniform_frame(self):
        self.source = self.source.with_suffix('.svg')
        self.source.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="8">'
                               '<rect width="10" height="8" fill="red"/></svg>')
        self.assertIn('margins', self.pack(status=2)['message'])
        self.assertFalse(self.out.exists())
        meta = self.pack('--margins', '1,2,3,4')
        self.assertEqual(meta['margins'], dict(left=1, top=2, right=3, bottom=4))
        self.assertEqual(meta['padding'], meta['margins'])
        with Image.open(self.out / 'preview-420x160.png') as preview:
            self.assertEqual(preview.getpixel((419, 159)), (255, 0, 0, 255))

    def test_missing_source_and_parent_do_not_create_a_bundle(self):
        self.out = self.out / 'nested'
        self.assertIn('destination', self.pack(status=2)['message'].lower())
        self.assertFalse(self.out.parent.exists())
        self.out = self.out.parent
        self.source.unlink()
        self.assertIn('source', self.pack(status=2)['message'].lower())
        self.assertFalse(self.out.exists())

    def test_negative_first_margin_reports_argument_error(self):
        error = self.pack('--margins', '-1,2,3,4', status=2)
        self.assertEqual(error['code'], 'VECTOR_RIG2D_ARGUMENT')
        self.assertIn('--margins', error['message'])
        self.assertNotIn('-1,2,3,4', str(error))
        self.assertFalse(self.out.exists())

    def test_bad_margins_and_existing_empty_directory(self):
        for margins in ('1,2,3', '1,,2,3', '1,2,-1,3', '6,1,7,1'):
            with self.subTest(margins=margins):
                self.assertIn('margin', self.pack('--margins', margins, status=2)['message'].lower())
                self.assertFalse(self.out.exists())
        self.out.mkdir()
        self.assertIn('destination', self.pack(status=2)['message'].lower())
        self.assertEqual(list(self.out.iterdir()), [])


class NineSliceTests(unittest.TestCase):
    def test_css_fills_dialogue_frame_center(self):
        source = Path(__file__).resolve().parents[1] / 'examples/vector-rig2d/dialogue-frame.svg'
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'pack'
            meta = ns.pack_nineslice(source, out, margins=(16, 16, 16, 16))
            for name in [meta['css']['source'], *meta['previews']]:
                with Image.open(out / name) as image:
                    self.assertEqual(image.getpixel((image.width // 2, image.height // 2)),
                                     (27, 42, 65, 255))
            self.assertIs(meta['css'].get('fill'), True)

    def test_palette_transparency_in_all_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source.png'
            image = Image.new('P', (4, 4), 0)
            image.putpalette([20, 40, 60, 80, 100, 120])
            image.putpixel((0, 0), 1)
            image.save(source, transparency=bytes([0, 10]))
            meta = ns.pack_nineslice(source, root / 'out', margins=(1, 1, 1, 1))
            for name in ['frame.png', 'frame.9.png', *meta['previews']]:
                with self.subTest(name=name), Image.open(root / 'out' / name) as output:
                    offset = 1 if name == 'frame.9.png' else 0
                    self.assertEqual(output.getpixel((offset, offset)), (80, 100, 120, 10))
                    self.assertEqual(output.getpixel((offset + 1, offset)), (20, 40, 60, 0))

    def test_low_depth_gray_transparency_in_all_outputs(self):
        for depth, key in [(2, 2), (4, 15)]:
            with self.subTest(depth=depth), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                header = struct.pack('>IIBBBBB', 4, 4, depth, 0, 0, 0, 0)
                # The first sample is keyed and the other three are opaque black.
                row = bytes((0, key << (8 - depth))) + bytes(depth // 2 - 1)
                source = root / 'source.png'
                source.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
                                   + chunk(b'tRNS', struct.pack('>H', key))
                                   + chunk(b'IDAT', zlib.compress(row * 4)) + chunk(b'IEND', b''))
                meta = ns.pack_nineslice(source, root / 'out', margins=(1, 1, 1, 1))
                for name in ['frame.png', 'frame.9.png', *meta['previews']]:
                    with self.subTest(name=name), Image.open(root / 'out' / name) as output:
                        offset = 1 if name == 'frame.9.png' else 0
                        self.assertEqual(output.getpixel((offset, offset))[3], 0)
                        self.assertEqual(output.getpixel((offset + 1, offset))[3], 255)

    def test_png_text_cannot_override_image_metadata(self):
        for gamma in (None, 45455):
            with self.subTest(gamma=gamma), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                info = PngInfo()
                if gamma is not None:
                    info.add(b'gAMA', struct.pack('>I', gamma))
                info.add_text('gamma', 'linear')
                info.add_text('chromaticity', 'description', zip=True)
                info.add_itxt('srgb', 'description')
                source = root / 'source.png'
                frame().save(source, pnginfo=info)
                data = source.read_bytes()
                source.write_bytes(data[:-12] + chunk(b'tEXt', b'icc_profile\0description') + data[-12:])
                meta = ns.pack_nineslice(source, root / 'out')
                for name in ['frame.png', 'frame.9.png', *meta['previews']]:
                    with self.subTest(name=name), Image.open(root / 'out' / name) as output:
                        self.assertEqual(output.info.get('gamma'), None if gamma is None else 0.45455)
                        for field in ('chromaticity', 'srgb', 'icc_profile'):
                            self.assertNotIn(field, output.info)

    def test_rejects_16bit_rgb_before_false_band_detection(self):
        # The three interior columns differ only in the low byte of red.
        reds = (0, 32768, 32769, 32770, 65535)
        greens = (0, 32768, 32768, 32768, 65535)
        rows = b''.join(b'\0' + b''.join(struct.pack('>HHH', r, g, 0) for r in reds)
                        for g in greens)
        header = struct.pack('>IIBBBBB', 5, 5, 16, 2, 0, 0, 0)
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / 'source.png', Path(tmp) / 'out'
            source.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
                               + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))
            with self.assertRaisesRegex(ValueError, '16-bit'):
                ns.pack_nineslice(source, out)
            self.assertFalse(out.exists())

    def test_rejects_16bit_png_with_explicit_margins(self):
        for color_type, channels, transparent in [(0, 1, False), (0, 1, True), (2, 3, True),
                                                   (2, 3, False), (4, 2, False), (6, 4, False)]:
            with self.subTest(color_type=color_type, transparent=transparent), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / 'source.png'
                header = struct.pack('>IIBBBBB', 5, 5, 16, color_type, 0, 0, 0)
                row = b'\0' + b''.join(struct.pack('>H', v) * channels
                                       for v in (32768, 32769, 0, 255, 65535))
                key = chunk(b'tRNS', struct.pack('>H', 32768) * channels) if transparent else b''
                source.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + key
                                   + chunk(b'IDAT', zlib.compress(row * 5)) + chunk(b'IEND', b''))
                with self.assertRaisesRegex(ValueError, '16-bit'):
                    ns.pack_nineslice(source, root / 'out', margins=(1, 1, 1, 1))
                self.assertFalse((root / 'out').exists())

    def test_rejects_cicp_display_p3_before_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source.png'
            frame().convert('RGB').save(source)
            data = source.read_bytes()
            # Insert after IHDR directly because some Pillow versions omit cICP.
            p3 = chunk(b'cICP', bytes((12, 13, 0, 1)))
            for preceding in (b'', chunk(b'gAMA', struct.pack('>I', 45455))):
                with self.subTest(preceding=preceding):
                    out = root / ('gamma' if preceding else 'alone')
                    source.write_bytes(data[:33] + preceding + p3 + data[33:])
                    with self.assertRaisesRegex(ValueError, 'cICP'):
                        ns.pack_nineslice(source, out)
                    self.assertFalse(out.exists())

    def test_invalid_source_components(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame().save(root / 'frame.png')
            (root / 'frame.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><rect width="8" height="8"/></svg>')
            parents = [root / 'missing']
            if os.name == 'posix':
                # Windows normalizes '..' before looking up the preceding component.
                parents.extend([root / 'missing' / '..', root / 'frame.png' / '..'])
            for name in ('frame.png', 'frame.svg'):
                for parent in parents:
                    with self.subTest(name=name, parent=parent):
                        out = root / 'out'
                        with self.assertRaises(ValueError):
                            ns.pack_nineslice(parent / name, out, margins=(1, 1, 1, 1))
                        self.assertFalse(out.exists())

    def test_unsupported_png_profiles_are_rejected_before_publication(self):
        gray = gray_profile()
        self.assertEqual(ImageCms.ImageCmsProfile(io.BytesIO(gray)).profile.xcolor_space, 'GRAY')
        rgb = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode, profile in [('L', gray), ('LA', gray), ('RGB', gray),
                                  ('L', rgb), ('RGBA', b'invalid profile')]:
                with self.subTest(mode=mode, profile=profile[:20]):
                    Image.new(mode, (5, 5)).save(root / 'source.png', icc_profile=profile)
                    with self.assertRaisesRegex(ValueError, 'ICC profile'):
                        ns.pack_nineslice(root / 'source.png', root / 'out', margins=(1, 1, 1, 1))
                    self.assertEqual({p.name for p in root.iterdir()}, {'source.png'})

    def test_corrupt_iccp_and_tagged_16bit_gray_alpha_are_rejected(self):
        rgb = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        for depth, color_type, compressed in [(8, 6, b'broken zlib'), (16, 4, zlib.compress(rgb))]:
            with self.subTest(depth=depth), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                # Both formats use four bytes per pixel plus one filter byte per row.
                header = struct.pack('>IIBBBBB', 5, 5, depth, color_type, 0, 0, 0)
                source = root / 'source.png'
                source.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
                                   + chunk(b'iCCP', b'RGB\0\0' + compressed)
                                   + chunk(b'IDAT', zlib.compress(bytes(5 * 21)))
                                   + chunk(b'IEND', b''))
                with self.assertRaisesRegex(ValueError, 'ICC profile'):
                    ns.pack_nineslice(source, root / 'out', margins=(1, 1, 1, 1))
                self.assertFalse((root / 'out').exists())

    def test_png_color_chunks_are_preserved_in_all_outputs(self):
        for chunk_type in (b'gAMA', b'sRGB'):
            with self.subTest(chunk=chunk_type), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                info = PngInfo()
                if chunk_type == b'gAMA':
                    info.add(b'gAMA', struct.pack('>I', 100000))
                    info.add(b'cHRM', struct.pack('>8I', 31270, 32900, 64000, 33000,
                                                 30000, 60000, 15000, 6000))
                    keys = ('gamma', 'chromaticity')
                else:
                    info.add(b'sRGB', b'\0')
                    keys = ('srgb',)
                frame().save(root / 'source.png', pnginfo=info)
                meta = ns.pack_nineslice(root / 'source.png', root / 'out')
                with Image.open(root / 'source.png') as source:
                    for name in ['frame.png', 'frame.9.png', *meta['previews']]:
                        with self.subTest(name=name), Image.open(root / 'out' / name) as output:
                            for key in keys:
                                self.assertEqual(output.info.get(key), source.info[key])

    def assert_empty_stages(self, parent, count=1):
        wrappers = list(parent.glob('.nineslice-*'))
        self.assertEqual(len(wrappers), count)
        for wrapper in wrappers:
            self.assertEqual(list(wrapper.iterdir()), [])

    def test_publication_keeps_the_original_parent_and_stage(self):
        for move_parent in (True, False):
            with self.subTest(move_parent=move_parent), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, parent, moved = root / 'source.png', root / 'parent', root / 'moved'
                frame().save(source)
                parent.mkdir()
                ninepatch = ns._ninepatch

                def replace_after_frame(*args):
                    wrapper, = parent.glob('.nineslice-*')
                    original = parent if move_parent else wrapper
                    if os.name == 'nt':
                        with self.assertRaises(OSError):
                            original.rename(moved)
                    else:
                        original.rename(moved)
                        (wrapper / 'payload').mkdir(parents=True)
                        (wrapper / 'payload/frame.png').write_bytes(b'foreign')
                    return ninepatch(*args)

                with mock.patch.object(ns, '_ninepatch', side_effect=replace_after_frame) as replace:
                    meta = ns.pack_nineslice(source, parent / 'out')
                replace.assert_called_once()
                published = parent / 'out'
                if os.name == 'nt':
                    self.assert_empty_stages(parent)
                else:
                    replacements = list(parent.glob('.nineslice-*/payload'))
                    self.assertEqual(len(replacements), 1, 'replacement payload removed')
                    foreign = replacements[0]
                    self.assertEqual(list(foreign.iterdir()), [foreign / 'frame.png'])
                    self.assertEqual((foreign / 'frame.png').read_bytes(), b'foreign')
                    if move_parent:
                        self.assertFalse(published.exists())
                        published = moved / 'out'
                        self.assert_empty_stages(moved)
                    else:
                        self.assertEqual(list(moved.iterdir()), [])
                self.assertEqual(json.loads((published / 'metadata.json').read_bytes()), meta)
                with Image.open(published / 'frame.png') as result:
                    self.assertEqual(result.tobytes(), frame().tobytes())

    def test_replaced_inner_payload_is_never_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, destination = root / 'source.png', root / 'out'
            frame().save(source)
            ninepatch = ns._ninepatch

            def replace_after_frame(*args):
                payload, = root.glob('.nineslice-*/payload')
                if os.name == 'nt':
                    with self.assertRaises(OSError):
                        payload.rename(payload.with_name('old'))
                else:
                    payload.rename(payload.with_name('old'))
                    payload.mkdir()
                    (payload / 'foreign').touch()
                return ninepatch(*args)

            with mock.patch.object(ns, '_ninepatch', side_effect=replace_after_frame) as replace:
                if os.name == 'nt':
                    ns.pack_nineslice(source, destination)
                    self.assertTrue((destination / 'frame.png').is_file())
                else:
                    with self.assertRaises(OSError):
                        ns.pack_nineslice(source, destination)
                    self.assertFalse(destination.exists())
            replace.assert_called_once()
            self.assert_empty_stages(root)

    def test_verifies_every_staged_file_and_inventory_before_publication(self):
        for name in ('frame.png', 'frame.9.png', 'preview-200x80.png', 'preview-420x160.png',
                     'metadata.json', 'extra'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, destination = root / 'source.png', root / 'out'
                frame().save(source)
                real_open = io.open
                changed = False

                @contextmanager
                def damage_pack(metadata):
                    nonlocal changed
                    with metadata:
                        yield metadata
                    payload, = root.glob('.nineslice-*/payload')
                    if name == 'extra':
                        (payload / name).touch()
                    else:
                        with real_open(payload / name, 'r+b') as stream:
                            stream.write(b'!')
                    changed = True

                def corrupt_after_write(file, mode='r', *args, **kwargs):
                    stream = real_open(file, mode, *args, **kwargs)
                    if mode in ('w', 'wb', 'xb') and Path(file).name == 'metadata.json':
                        return damage_pack(stream)
                    return stream

                with mock.patch.object(io, 'open', corrupt_after_write), self.assertRaises(OSError):
                    ns.pack_nineslice(source, destination)
                self.assertTrue(changed)
                self.assertFalse(destination.exists())
                self.assert_empty_stages(root)

    def test_destination_parent_rejects_traversal_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, target = root / 'source.png', root / 'target'
            frame().save(source)
            target.mkdir()
            parents = [target / '..' / 'target']
            if os.name == 'posix':
                link = root / 'alias'
                link.symlink_to(target, target_is_directory=True)
                parents.append(link)
            for index, parent in enumerate(parents):
                with self.subTest(parent=parent):
                    name = f'out-{index}'
                    with self.assertRaises((OSError, ValueError)):
                        ns.pack_nineslice(source, parent / name)
                    self.assertFalse((target / name).exists())

    def test_unavailable_pinning_creates_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source.png'
            frame().save(source)
            if os.name == 'nt':
                unavailable = mock.patch('atomic_windows._api', side_effect=OSError(errno.ENOTSUP, 'unsupported'))
            else:
                unavailable = mock.patch('atomic_publish.private_stage_fd_supported', return_value=False)
            with unavailable, self.assertRaises(OSError) as error:
                ns.pack_nineslice(source, root / 'out')
            self.assertEqual(error.exception.errno, errno.ENOTSUP)
            self.assertEqual(list(root.iterdir()), [source])

    def test_failed_save_preserves_competing_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, destination = root / 'source.png', root / 'out'
            frame().save(source)
            save = Image.Image.save

            def fail_during_save(image, stream, *args, **kwargs):
                if image.size == (15, 13):  # Android nine-patch, after writing the frame
                    destination.mkdir(exist_ok=True)
                    (destination / 'other.txt').write_text('keep')
                    raise OSError('disk full')
                return save(image, stream, *args, **kwargs)

            with mock.patch.object(Image.Image, 'save', fail_during_save):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    ns.pack_nineslice(source, destination)
            self.assertEqual((destination / 'other.txt').read_text(), 'keep')
            self.assert_empty_stages(root)
            self.assertEqual(list(destination.iterdir()), [destination / 'other.txt'])

    def test_publication_does_not_replace_existing_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, destination = root / 'source.png', root / 'out'
            frame().save(source)
            if os.name == 'nt':
                from atomic_windows import PrivateStage
                owner, method = PrivateStage, 'publish_to'
            else:
                owner, method = ns, 'rename_no_replace_at'
            publish = getattr(owner, method)
            for count, kind in enumerate(('empty directory', 'file'), start=1):
                with self.subTest(kind=kind):
                    def compete(*args):
                        if kind == 'empty directory':
                            destination.mkdir()
                        else:
                            destination.write_text('keep')
                        publish(*args)

                    with mock.patch.object(owner, method, compete):
                        with self.assertRaises(OSError if os.name == 'nt' else FileExistsError):
                            ns.pack_nineslice(source, destination)
                    if kind == 'empty directory':
                        self.assertEqual(list(destination.iterdir()), [])
                        destination.rmdir()
                    else:
                        self.assertEqual(destination.read_text(), 'keep')
                        destination.unlink()
                    self.assert_empty_stages(root, count)

    def test_png_color_profile_is_preserved_in_all_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
            frame().save(root / 'source.png', icc_profile=profile)
            meta = ns.pack_nineslice(root / 'source.png', root / 'out')
            for name in ['frame.png', 'frame.9.png', *meta['previews']]:
                with self.subTest(name=name), Image.open(root / 'out' / name) as output:
                    self.assertEqual(output.info.get('icc_profile'), profile)

    def test_detect_pack_corners_and_metadata(self):
        im = frame()
        self.assertEqual(ns.detect_margins(im), (4, 3, 5, 4))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            im.save(root / 'frame.png')
            result = ns.pack_nineslice(root / 'frame.png', root / 'out', padding=(2, 1, 3, 2))
            meta = json.loads((root / 'out' / 'metadata.json').read_text())
            self.assertEqual(meta, result)
            self.assertEqual(meta['margins'], dict(left=4, top=3, right=5, bottom=4))
            self.assertEqual(meta['css']['border_image_slice'], [3, 5, 4, 4])
            self.assertEqual(meta['godot4']['texture_margin'], dict(left=4, top=3, right=5, bottom=4))
            self.assertEqual(meta['godot4']['content_margin'], dict(left=2, top=1, right=3, bottom=2))
            self.assertEqual(meta['ninepatch']['stretch'], dict(left=4, top=3, right=5, bottom=4))
            nine = Image.open(root / 'out' / meta['ninepatch']['file']).convert('RGBA')
            self.assertEqual(nine.crop((1, 1, 14, 12)).tobytes(), im.tobytes())
            self.assertEqual([nine.getpixel((x, 0)) for x in range(1, 14)], [(0,0,0,255) if 4 <= x-1 < 8 else (0,0,0,0) for x in range(1,14)])
            self.assertEqual([nine.getpixel((x, 12)) for x in range(1, 14)], [(0,0,0,255) if 2 <= x-1 < 10 else (0,0,0,0) for x in range(1,14)])
            self.assertEqual([nine.getpixel((0, y)) for y in range(1, 12)], [(0,0,0,255) if 3 <= y-1 < 7 else (0,0,0,0) for y in range(1,12)])
            self.assertEqual([nine.getpixel((14, y)) for y in range(1, 12)], [(0,0,0,255) if 1 <= y-1 < 9 else (0,0,0,0) for y in range(1,12)])
            for point in ((0,0), (14,0), (0,12), (14,12)):
                self.assertEqual(nine.getpixel(point), (0,0,0,0))
            for size in ((39, 33), (200, 80), (420, 160)):
                out = ns.stretch(im, (4, 3, 5, 4), size) if size == (39, 33) else Image.open(root / 'out' / f'preview-{size[0]}x{size[1]}.png').convert('RGBA')
                for x0, x1, dx in ((0, 4, 0), (8, 13, size[0] - 5)):
                    for y0, y1, dy in ((0, 3, 0), (7, 11, size[1] - 4)):
                        self.assertEqual(im.crop((x0,y0,x1,y1)).tobytes(), out.crop((dx,dy,dx+x1-x0,dy+y1-y0)).tobytes())

    def test_uniform_ambiguous_and_missing_band(self):
        with self.assertRaisesRegex(ValueError, 'reliable'):
            ns.detect_margins(Image.new('RGBA', (8, 8), 'red'))
        im = Image.new('RGBA', (8, 8))
        for y in range(8):
            for x in range(8):
                im.putpixel((x,y), ((x if x < 3 else x-1 if x < 6 else x-2)*20, y*20, 0, 255))
        with self.assertRaisesRegex(ValueError, 'reliable'):
            ns.detect_margins(im)

    def test_invalid_before_writing_and_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame().save(root/'source.png')
            for margins, padding in [((7, 0, 6, 0), (0,0,0,0)), ((-1,0,0,0),(0,0,0,0)), ((1,1,1,1),(0,6,0,5)), ((1.5,1,1,1),(0,0,0,0))]:
                with self.subTest(margins=margins, padding=padding), self.assertRaises(ValueError):
                    ns.pack_nineslice(root/'source.png', root/'out', margins=margins, padding=padding)
                self.assertFalse((root/'out').exists())
            ns.pack_nineslice(root/'source.png', root/'out', margins=(2,2,3,3))

    def test_previews_fit_large_borders(self):
        for size, margins, expected in [
            ((220, 12), (100, 2, 100, 2), [(201, 80), (420, 160)]),
            ((500, 300), (230, 90, 220, 110), [(451, 201), (452, 202)]),
        ]:
            with self.subTest(size=size), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                image = Image.new('RGBA', size, 'red')
                left, top, right, bottom = margins
                image.paste('blue', (left, top, size[0] - right, size[1] - bottom))
                image.save(root / 'source.png')
                meta = ns.pack_nineslice(root / 'source.png', root / 'out', margins=margins)
                self.assertEqual(meta['previews'], [f'preview-{w}x{h}.png' for w, h in expected])
                for name, dimensions in zip(meta['previews'], expected):
                    with Image.open(root / 'out' / name) as preview:
                        self.assertEqual(preview.size, dimensions)
                        self.assertEqual(preview.getchannel('B').getbbox(),
                                         (left, top, preview.width - right, preview.height - bottom))

    def test_preview_margins_and_input_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                ns.stretch(frame(), (4,3,5,4), (9, 10))
            (root/'bad.png').write_bytes(b'not a PNG')
            with self.assertRaises(ValueError):
                ns.pack_nineslice(root/'bad.png', root/'out', margins=(1,1,1,1))

    def test_fractional_svg_size_rejected_before_rasterization(self):
        for attributes in ('width="10.5" height="8"', 'width="10" height="8.00000000000000001"',
                           'width="10" viewBox="0 0 4 3"'):
            with self.subTest(attributes=attributes), tempfile.TemporaryDirectory() as tmp:
                source, out = Path(tmp) / 'frame.svg', Path(tmp) / 'out'
                source.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" {attributes}>'
                                  '<rect width="10" height="8"/></svg>')
                with mock.patch.object(ns, 'rasterize', wraps=ns.rasterize) as render:
                    with self.assertRaisesRegex(ValueError, 'whole-pixel'):
                        ns.pack_nineslice(source, out, margins=(2, 2, 2, 2))
                    render.assert_not_called()
                self.assertFalse(out.exists())

    def test_svg_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'frame.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="8"><rect width="10" height="8" fill="red"/></svg>')
            result = ns.pack_nineslice(root/'frame.svg', root/'out', margins=(2,2,2,2))
            self.assertEqual(result['source_size'], [10,8])
