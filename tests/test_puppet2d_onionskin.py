"""Onion-skin and motion-arc previews on synthetic frames; no artwork judgment."""
import contextlib
import errno
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from fixture_workflow import build_run, hatch, record_fixture_review, small_profile
from extract_strip_frames import pixels
import inspect_frames
import puppet2d_onionskin as onion
from review_ui import build_review

OPTIONS = onion.OnionSkinOptions
SIZE = (40, 30)


def block(x, y=10, color=(200, 180, 40, 255), size=SIZE):
    """A 4x4 opaque block on a clean transparent canvas."""
    image = Image.new('RGBA', size)
    ImageDraw.Draw(image).rectangle((x, y, x + 3, y + 3), fill=color)
    return image


def tinted(color, tint, strength):
    """What one opaque pixel becomes after the documented tint."""
    return Image.blend(Image.new('RGB', (1, 1), color[:3]), Image.new('RGB', (1, 1), tint), strength).getpixel((0, 0))


class Workspace(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='onion-skin-')
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name).resolve()

    def sequence(self, images, name='frames', pattern='{:02d}.png'):
        folder = self.home / name
        folder.mkdir()
        for index, image in enumerate(images):
            image.save(folder / pattern.format(index))
        return folder

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = onion.main([str(arg) for arg in args])
        return code, json.loads(out.getvalue() or err.getvalue())


class CompositeTests(Workspace):
    def test_ghosts_are_tinted_by_side_and_fade_exponentially(self):
        frames = [block(x) for x in (0, 8, 16, 24, 32)]
        options = OPTIONS(2, 2, opacity=.8, falloff=.5, tint_strength=.75)
        result = onion.onion_skin(frames, 2, options)
        self.assertEqual((result.mode, result.size), ('RGBA', SIZE))
        expected = {0: (options.before_tint, .4), 8: (options.before_tint, .8),
                    24: (options.after_tint, .8), 32: (options.after_tint, .4)}
        for x, (tint, opacity) in expected.items():
            self.assertEqual(result.getpixel((x + 1, 11)),
                             (*tinted((200, 180, 40), tint, .75), round(255 * opacity)), x)
        self.assertEqual(result.getpixel((17, 11)), (200, 180, 40, 255))

    def test_no_pixel_leaks_outside_the_drawn_silhouettes(self):
        # Blocks touch every canvas edge, where a wrapped or shifted paste would show.
        frames = [block(0, 0), block(36, 0), block(18, 13), block(0, 26), block(36, 26)]
        for frame in frames:  # Hidden color under zero alpha must not surface either.
            frame_access = frame.load()
            frame_access[20, 5] = (255, 0, 255, 0)
        for index in range(5):
            result = onion.onion_skin(frames, index, OPTIONS(4, 4, loop=True))
            covered = Image.new('L', SIZE)
            for frame in frames:
                covered.paste(255, mask=frame.getchannel('A'))
            outside = [pixel for pixel, inside in zip(pixels(result), covered.tobytes()) if not inside]
            self.assertEqual(set(outside), {(0, 0, 0, 0)})
            self.assertEqual([p[3] > 0 for p, c in zip(pixels(result), covered.tobytes()) if c], [True] * 80)

    def test_current_frame_stays_exact_above_overlapping_ghosts(self):
        frames = [block(10), block(11), block(12)]
        result = onion.onion_skin(frames, 1, OPTIONS(1, 1, opacity=1.0))
        self.assertEqual({result.getpixel((x, y)) for x in range(11, 15) for y in range(10, 14)}, {(200, 180, 40, 255)})
        self.assertEqual(result.getpixel((10, 10))[:3], tinted((200, 180, 40), OPTIONS().before_tint, .75))
        self.assertEqual(result.getpixel((15, 10))[:3], tinted((200, 180, 40), OPTIONS().after_tint, .75))

    def test_nearest_ghost_is_painted_above_further_ones(self):
        frames = [block(10, color=(0, 0, 0, 255)), block(10, color=(255, 255, 255, 255)), block(30)]
        result = onion.onion_skin(frames, 2, OPTIONS(2, 0, opacity=1.0, falloff=1.0, tint_strength=0.0))
        self.assertEqual(result.getpixel((11, 11)), (255, 255, 255, 255))

    def test_semitransparent_edges_survive_without_ghosts(self):
        frame = block(5, color=(90, 30, 200, 77))
        self.assertEqual(onion.onion_skin([frame], 0, OPTIONS(0, 0)).tobytes(), frame.tobytes())

    def test_neighbours_stop_at_the_ends_or_wrap_once(self):
        def names(index, count, **values):
            return [(target, side) for _, target, side in onion.neighbours(index, count, OPTIONS(**values))]
        self.assertEqual(names(0, 5), [(1, 'after'), (2, 'after')])
        self.assertEqual(names(4, 5), [(3, 'before'), (2, 'before')])
        self.assertEqual(names(0, 5, loop=True), [(4, 'before'), (1, 'after'), (3, 'before'), (2, 'after')])
        # A two-frame loop shows its other frame once, in its unwrapped direction.
        self.assertEqual(names(0, 2, loop=True), [(1, 'after')])
        self.assertEqual(names(1, 2, loop=True), [(0, 'before')])
        self.assertEqual(names(0, 1, loop=True), [])
        for index in range(4):
            listed = [target for target, _ in names(index, 4, before_frames=16, after_frames=16, loop=True)]
            self.assertEqual(sorted(listed), [i for i in range(4) if i != index])
        with self.assertRaisesRegex(ValueError, 'outside'):
            onion.neighbours(-1, 3, OPTIONS())

    def test_options_reject_unusable_values(self):
        for values in ({'before_frames': -1}, {'after_frames': 17}, {'before_frames': True}, {'opacity': 1.1},
                       {'opacity': float('nan')}, {'falloff': 0}, {'falloff': float('inf')}, {'tint_strength': '1'},
                       {'before_tint': (0, 0, 256)}, {'after_tint': (0, 0)}, {'loop': 1}):
            with self.subTest(values), self.assertRaises(ValueError):
                OPTIONS(**values)

    def test_mismatched_frames_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'share one'):
            onion.onion_skin([block(1), block(1, size=(41, 30))], 0)
        with self.assertRaisesRegex(ValueError, 'RGBA'):
            onion.onion_skin([Image.new('RGB', SIZE)], 0)


class MotionArcTests(Workspace):
    def test_center_of_mass_weights_alpha_exactly(self):
        self.assertEqual(onion.center_of_mass(block(8, 4)), [10.0, 6.0])
        image = Image.new('RGBA', (10, 1))
        image.putpixel((0, 0), (1, 1, 1, 50))
        image.putpixel((9, 0), (1, 1, 1, 150))
        self.assertEqual(onion.center_of_mass(image), [(.5 * 50 + 9.5 * 150) / 200, .5])

    def test_frames_without_a_silhouette_have_no_center(self):
        self.assertIsNone(onion.center_of_mass(Image.new('RGBA', SIZE)))
        self.assertIsNone(onion.center_of_mass(Image.new('RGBA', SIZE, 'red')))

    def test_arc_marks_points_and_colors_by_time(self):
        options = OPTIONS()
        image = onion.draw_motion_arc(Image.new('RGBA', SIZE), [[4.5, 15.5], [20.5, 15.5], [36.5, 15.5]], 1, options)
        self.assertEqual(image.size, SIZE)
        self.assertEqual(image.getpixel((10, 15)), (*options.before_tint, 255))
        self.assertEqual(image.getpixel((30, 15)), (*options.after_tint, 255))
        self.assertEqual(image.getpixel((20, 15)), (255, 255, 255, 255))
        drawn = image.getchannel('A').getbbox()
        self.assertTrue(drawn[1] >= 12 and drawn[3] <= 19, drawn)

    def test_missing_point_leaves_a_gap_and_loops_close(self):
        gap = onion.draw_motion_arc(Image.new('RGBA', SIZE), [[4.5, 5.5], None, [36.5, 5.5]], 0)
        self.assertEqual(gap.getpixel((20, 5)), (0, 0, 0, 0))
        corners = [[4.5, 5.5], [36.5, 5.5], [36.5, 25.5]]
        for loop in (False, True):
            image = onion.draw_motion_arc(Image.new('RGBA', SIZE), corners, 0, OPTIONS(loop=loop))
            self.assertEqual(image.getpixel((20, 15))[3] > 0, loop)

    def test_points_beyond_the_canvas_are_clipped(self):
        image = onion.draw_motion_arc(Image.new('RGBA', SIZE), [[-65536, -65536], [65536, 65536]], 0)
        self.assertEqual(image.size, SIZE)

    def test_invalid_points_are_rejected(self):
        for bad in ([[1, 2]], [[1, 2], [3]], [[1, 2], [1, float('nan')]], [[1, 2], [1, float('inf')]],
                    [[1, 2], [True, 1]], [[1, 2], [10 ** 400, 1]], [[1, 2], 'ab'], {'a': 1, 'b': 2}, None):
            with self.subTest(bad), self.assertRaises(ValueError):
                onion.validate_points(bad, 2)


class SequenceTests(Workspace):
    def test_cli_writes_previews_and_measured_spacing(self):
        folder = self.sequence([block(x) for x in (0, 4, 16, 20)])
        before = {path.name: path.read_bytes() for path in folder.iterdir()}
        code, result = self.run_cli('--frames', folder, '--output', self.home / 'out', '--motion-arc')
        self.assertEqual((code, result['warnings']), (0, []))
        self.assertEqual(result['previews'], ['00.png', '01.png', '02.png', '03.png'])
        report = json.loads((self.home / 'out/onion-skin.json').read_text(encoding='utf-8'))
        self.assertEqual([frame['arc_step_px'] for frame in report['frames']], [None, 4.0, 12.0, 4.0])
        self.assertEqual(report['frames'][1]['before'], [0])
        self.assertEqual(report['frames'][1]['after'], [2, 3])
        self.assertEqual(report['frames'][0]['source_sha256'], hatch.digest(folder / '00.png'))
        self.assertNotIn(str(self.home), json.dumps(report))
        for name in result['previews']:
            with Image.open(self.home / 'out' / name) as image:
                self.assertEqual((image.mode, image.size), ('RGBA', SIZE))
        self.assertEqual({path.name: path.read_bytes() for path in folder.iterdir()}, before)
        self.assertEqual(sorted(p.name for p in self.home.iterdir()), ['frames', 'out'])

    def test_output_is_deterministic(self):
        folder = self.sequence([block(x) for x in (0, 9, 20)])
        for name in ('first', 'second'):
            self.run_cli('--frames', folder, '--output', self.home / name, '--motion-arc', '--loop')
        for path in (self.home / 'first').iterdir():
            self.assertEqual(path.read_bytes(), (self.home / 'second' / path.name).read_bytes())

    def test_frames_sort_by_number_and_one_can_be_selected(self):
        folder = self.sequence([block(3 * i) for i in range(12)], pattern='shot-{}.png')
        code, result = self.run_cli('--frames', folder, '--output', self.home / 'out', '--frame', 10,
                                    '--before', 1, '--after', 1)
        self.assertEqual((code, result['previews']), (0, ['shot-10.png']))
        with Image.open(self.home / 'out/shot-10.png') as image:
            expected = onion.onion_skin([block(27), block(30), block(33)], 1, OPTIONS(1, 1))
            self.assertEqual(image.tobytes(), expected.tobytes())
        code, result = self.run_cli('--frames', folder, '--output', self.home / 'none', '--frame', 12)
        self.assertEqual(code, 1)
        self.assertFalse((self.home / 'none').exists())

    def test_tracked_socket_points_work_on_opaque_shots(self):
        folder = self.sequence([Image.new('RGBA', SIZE, (10, 60, 20, 255))] * 3)
        points = self.home / 'points.json'
        points.write_text(json.dumps({'points': [[5, 5], [15, 5], None]}))
        code, result = self.run_cli('--frames', folder, '--output', self.home / 'out', '--points', points)
        self.assertEqual(code, 0)
        self.assertIn('fully opaque', result['warnings'][0])
        report = json.loads((self.home / 'out/onion-skin.json').read_text())
        self.assertEqual([f['arc_step_px'] for f in report['frames']], [None, 10.0, None])
        self.assertEqual([f['center_of_mass'] for f in report['frames']], [None] * 3)
        with Image.open(self.home / 'out/00.png') as image:
            self.assertEqual(image.getpixel((10, 4)), (*OPTIONS().after_tint, 255))

    def test_linked_inputs_are_rejected_before_publication(self):
        frames = self.sequence([block(1)])
        external = self.home / 'external.png'
        block(10).save(external)
        link = frames / '01.png'
        try:
            link.symlink_to(external)
        except OSError as exc:
            self.skipTest(f'cannot create symlinks: {exc}')
        output = self.home / 'out'
        with self.assertRaisesRegex(ValueError, 'link'):
            onion.ordered_frames(frames)
        code, _ = self.run_cli('--frames', frames, '--output', output)
        self.assertEqual(code, 1)
        self.assertFalse(output.exists())
        with self.assertRaisesRegex(ValueError, 'stable regular file'):
            onion.render_sequence([link], output)
        self.assertFalse(output.exists())
        points = self.home / 'points.json'
        points.write_text('{"points": [null]}', encoding='utf-8')
        alias = self.home / 'alias.json'
        alias.symlink_to(points)
        with self.assertRaisesRegex(ValueError, 'stable JSON'):
            onion.read_points(alias)

    def test_untrusted_frames_fail_without_partial_output(self):
        good = io.BytesIO()
        block(1).save(good, format='PNG')
        good = good.getvalue()
        huge = bytearray(good)
        huge[16:24] = (100000).to_bytes(4, 'big') * 2
        animated = io.BytesIO()
        block(1).save(animated, format='PNG', save_all=True, append_images=[block(9)])
        gif = io.BytesIO()
        block(1).save(gif, format='GIF')
        other = io.BytesIO()
        block(1, size=(41, 30)).save(other, format='PNG')
        cases = {'text': b'not an image', 'empty': b'', 'truncated': good[:60], 'huge': bytes(huge),
                 'animated': animated.getvalue(), 'renamed-gif': gif.getvalue(), 'size': other.getvalue()}
        for name, data in cases.items():
            with self.subTest(name):
                folder = self.sequence([block(1), block(2)], name)
                (folder / '02.png').write_bytes(data)
                code, result = self.run_cli('--frames', folder, '--output', self.home / 'out')
                self.assertEqual(code, 1)
                self.assertIn('02.png', result['error'])
                self.assertNotIn(str(self.home), result['error'])
                self.assertFalse((self.home / 'out').exists())
                self.assertFalse(any(p.name.startswith('.onion') for p in self.home.iterdir()))

    def test_ambiguous_or_incomplete_numbering_is_rejected(self):
        for name, files, message in (('gap', ('0.png', '2.png'), 'frame 1 is missing'),
                                     ('duplicate', ('1.png', '01.png'), 'same frame number'),
                                     ('unnumbered', ('0.png', 'cover.png'), 'end with their frame number'),
                                     ('none', ('notes.txt',), 'no numbered')):
            with self.subTest(name):
                folder = self.home / name
                folder.mkdir()
                for file in files:
                    block(1).save(folder / file, format='PNG')
                with self.assertRaisesRegex(ValueError, message):
                    onion.ordered_frames(folder)
        with self.assertRaisesRegex(ValueError, 'does not exist'):
            onion.ordered_frames(self.home / 'absent')

    if hasattr(os, 'mkfifo'):  # Defined only where it can run: the delivery gate rejects new skips.
        def test_named_pipes_do_not_block(self):
            folder = self.sequence([block(1)])
            os.mkfifo(folder / '01.png')
            self.assertEqual([p.name for p in onion.ordered_frames(folder)[0]], ['00.png'])
            os.mkfifo(self.home / 'points.json')
            with self.assertRaisesRegex(ValueError, 'JSON file'):
                onion.read_points(self.home / 'points.json')

    def test_malformed_points_files_are_rejected(self):
        folder, points = self.sequence([block(1), block(2)]), self.home / 'points.json'
        for text in ('', '[', '[' * 200000, '[]', '{"points": 3}', '{"points": [[1, 2]]}', '{"points": [[1, 2], [1, NaN]]}',
                     '{"points": [[1, 2], [1, 1e999]]}', '{"points": [null, null], "extra": 1}'):
            with self.subTest(text[:30]):
                points.write_text(text)
                code, _ = self.run_cli('--frames', folder, '--output', self.home / 'out', '--points', points)
                self.assertEqual(code, 1)
                self.assertFalse((self.home / 'out').exists())

    def test_destination_is_never_replaced_or_nested_in_the_source(self):
        folder, keep = self.sequence([block(1)]), self.home / 'keep'
        keep.mkdir()
        (keep / 'note.txt').write_text('mine')
        for output in (keep, folder, folder / 'out', self.home):
            with self.subTest(output.name):
                self.assertEqual(self.run_cli('--frames', folder, '--output', output)[0], 1)
        self.assertEqual([p.name for p in keep.iterdir()], ['note.txt'])
        self.assertEqual([p.name for p in folder.iterdir()], ['00.png'])

    def test_working_memory_bound_precedes_decoding(self):
        folder = self.sequence([block(1)] * 2)
        with mock.patch.object(onion, 'MAX_WORK_BYTES', SIZE[0] * SIZE[1] * 4 * 6):
            self.assertEqual(self.run_cli('--frames', folder, '--output', self.home / 'ok', '--before', 1, '--after', 0)[0], 0)
            code, result = self.run_cli('--frames', folder, '--output', self.home / 'no', '--before', 1, '--after', 1)
        self.assertEqual(code, 1)
        self.assertIn('fewer before/after', result['error'])

    def test_webp_canvas_limits_precede_pillow_open(self):
        pixels = SIZE[0] * SIZE[1]
        for chunk, image, save_options in ((b'VP8 ', block(1).convert('RGB'), {}),
                                           (b'VP8L', block(1), {'lossless': True}),
                                           (b'VP8X', block(1), {})):
            with self.subTest(chunk=chunk):
                path = self.home / '00.webp'
                image.save(path, **save_options)
                self.assertEqual(path.read_bytes()[12:16], chunk)
                self.assertEqual(onion._Frames([path], 1)[0].size, SIZE)
                for limit, maximum, message in (('MAX_FRAME_PIXELS', pixels - 1, 'pixel bound'),
                                                ('MAX_WORK_BYTES', pixels * 4 * 5 - 1, 'fewer before/after')):
                    with self.subTest(limit=limit), mock.patch.object(onion, limit, maximum), \
                            mock.patch.object(Image, 'open', wraps=Image.open) as opened:
                        with self.assertRaisesRegex(ValueError, message):
                            onion._Frames([path], 1)[0]
                        opened.assert_not_called()

    def test_growing_input_is_rejected_after_a_bounded_read(self):
        frame = self.sequence([block(1)]) / '00.png'
        points = self.home / 'points.json'
        points.write_bytes(b'{"points": [null]}')
        fstat, fdopen = os.fstat, os.fdopen
        frames = onion._Frames([frame], 1)
        for path, limit, read in ((frame, 'MAX_FRAME_BYTES', lambda: frames[0]),
                                  (points, 'MAX_POINTS_BYTES', lambda: onion.read_points(points))):
            with self.subTest(limit=limit):
                last_size = path.stat().st_size
                reads = []

                def grow_after_stat(fd):
                    info = fstat(fd)
                    if info.st_size == last_size:
                        with path.open('ab') as stream:
                            stream.write(b' ' * 100)
                    return info

                def watch_read(*args, **kwargs):
                    stream = fdopen(*args, **kwargs)
                    stream.read = mock.Mock(wraps=stream.read)
                    reads.append(stream.read)
                    return stream

                with mock.patch.object(onion, limit, last_size), mock.patch.object(os, 'fstat', grow_after_stat), \
                        mock.patch.object(os, 'fdopen', watch_read), \
                        mock.patch.object(onion.json, 'loads', wraps=json.loads) as parse:
                    with self.assertRaises(ValueError):
                        read()
                self.assertEqual(path.stat().st_size, last_size + 100)
                self.assertEqual(len(reads), 1)
                reads[0].assert_called_once_with(last_size + 1)
                self.assertEqual(frames.hashes, {})
                parse.assert_not_called()

    def test_standalone_needs_only_the_base_raster_environment(self):
        frames = self.sequence([block(1)])
        points = self.home / 'points.json'
        points.write_text('{"points": [null]}', encoding='utf-8')
        script = ("import sys;sys.modules.update(numpy=None,jsonschema=None);sys.path.insert(0,sys.argv[1]);"
                  "import puppet2d_onionskin;sys.exit(puppet2d_onionskin.main(sys.argv[2:]))")
        command = [sys.executable, '-c', script, str(Path(onion.__file__).parent),
                   '--frames', str(frames), '--output', str(self.home / 'out'), '--points', str(points)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)['ok'])


class InspectionToggleTests(Workspace):
    def setUp(self):
        super().setUp()
        self.root = self.home / 'run'
        profile = small_profile()
        profile['states'][1]['playback'] = {'mode': 'once'}
        self.data = build_run(self.root, profile)

    def inspect(self, name, *flags):
        output = self.home / name
        with mock.patch.object(sys, 'argv', ['inspect_frames.py', '--frames-root', str(self.root / 'frames'),
                                             '--json-out', str(output), *flags]), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stop:
            inspect_frames.main()
        return stop.exception.code, json.loads(output.read_text(encoding='utf-8'))

    def test_inspection_toggle_adds_previews_without_changing_results(self):
        artifacts = hatch.artifact_hashes(self.root)
        code, plain = self.inspect('plain.json')
        self.assertEqual(code, 0)
        self.assertEqual(sorted(p.name for p in self.home.glob('*-onion-skin')), [])
        code, result = self.inspect('review.json', '--onion-skin')
        self.assertEqual(code, 0)
        skins = result.pop('onion_skin')
        self.assertEqual(result, plain)
        self.assertEqual(skins['folder'], 'review-onion-skin')
        folder = self.home / skins['folder']
        for state, loop in (('rest', True), ('jump', False)):
            entry = skins['states'][state]
            self.assertEqual(entry['previews'], [f'{state}/{i:02d}.png' for i in range(3)])
            report = json.loads((folder / entry['report']).read_text())
            self.assertEqual((report['options']['loop'], report['motion_arc']), (loop, 'center'))
            for preview in entry['previews']:
                with Image.open(folder / preview) as image:
                    self.assertEqual(image.size, (96, 96))
        self.assertEqual(hatch.artifact_hashes(self.root), artifacts)

    def test_onion_skin_inspection_rejects_hatch_run_reports(self):
        record_fixture_review(self.root, self.data)
        report = self.root / 'qa/review.json'
        original = report.read_bytes()
        artifacts = hatch.artifact_hashes(self.root)
        for destination in (report, self.root / 'final/extra.json',
                            self.root / 'qa/previews/extra/inspect.json', self.root):
            with self.subTest(destination=destination.name):
                with mock.patch.object(sys, 'argv', ['inspect_frames.py', '--frames-root', str(self.root / 'frames'),
                                                     '--json-out', str(destination), '--onion-skin']), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err, \
                        self.assertRaises(SystemExit) as stop:
                    inspect_frames.main()
                self.assertEqual(stop.exception.code, 2)
                self.assertIn('outside the Hatch run', err.getvalue())
                self.assertFalse(destination.with_name(destination.stem + '-onion-skin').exists())
        self.assertEqual(report.read_bytes(), original)
        self.assertFalse((self.root / 'qa/previews/extra').exists())
        self.assertEqual(hatch.artifact_hashes(self.root), artifacts)
        hatch.require_review(self.root, self.data)

    def test_existing_deliveries_stay_verifiable(self):
        record_fixture_review(self.root, self.data)
        package, export = self.home / 'package', self.home / 'export'
        hatch.package(self.root, self.data, package)
        hatch.export(self.root, self.data, export)
        receipt = hatch.verify_package(package)
        for delivery in (package, export):
            with self.subTest(delivery=delivery.name):
                original = hatch.tree_hashes(delivery)
                code, result = self.run_cli('--frames', delivery / 'frames/jump',
                                            '--output', delivery / 'extra/previews')
                self.assertEqual(code, 1)
                self.assertIn('outside', result['error'])
                for enabled in (True, False):
                    with self.assertRaisesRegex(ValueError, 'outside'):
                        build_review(self.root, self.data, delivery / 'extra/desk', onion_skin=enabled)
                    argv = ['inspect_frames.py', '--frames-root', str(self.root / 'frames'),
                            '--json-out', str(delivery / 'spritesheet.webp')]
                    if enabled:
                        argv.append('--onion-skin')
                    with mock.patch.object(sys, 'argv', argv), contextlib.redirect_stderr(io.StringIO()), \
                            self.assertRaises(SystemExit) as stop:
                        inspect_frames.main()
                    self.assertEqual(stop.exception.code, 2)
                self.assertFalse((delivery / 'extra').exists())
                self.assertEqual(hatch.tree_hashes(delivery), original)
        self.assertEqual(hatch.verify_package(package), receipt)

    def test_legacy_codex_packages_stay_installable(self):
        for sprite in ('spritesheet.webp', 'spritesheet.png'):
            with self.subTest(sprite=sprite):
                legacy = self.home / ('legacy-' + sprite.split('.')[1])
                legacy.mkdir()
                hatch.atomic(legacy / 'pet.json', {'id': 'fox', 'spritesheetPath': sprite})
                block(1).save(legacy / sprite)
                hatch._existing_install(legacy)
                original = hatch.tree_hashes(legacy)

                code, result = self.run_cli('--frames', self.root / 'frames/jump',
                                            '--output', legacy / 'inspection')
                self.assertEqual(code, 1)
                self.assertIn('outside', result['error'])
                with self.assertRaisesRegex(ValueError, 'outside'):
                    onion.new_destination(self.home / 'unused' / '..' / legacy.name / 'nested/previews',
                                          self.root / 'frames')
                for enabled in (True, False):
                    with self.assertRaisesRegex(ValueError, 'outside'):
                        build_review(self.root, self.data, legacy / 'desk', onion_skin=enabled)
                    for target in (legacy / sprite, legacy / 'report.json'):
                        argv = ['inspect_frames.py', '--frames-root', str(self.root / 'frames'),
                                '--json-out', str(target)]
                        if enabled:
                            argv.append('--onion-skin')
                        with mock.patch.object(sys, 'argv', argv), contextlib.redirect_stderr(io.StringIO()), \
                                self.assertRaises(SystemExit) as stop:
                            inspect_frames.main()
                        self.assertEqual(stop.exception.code, 2)
                self.assertEqual(hatch.tree_hashes(legacy), original)
                hatch._existing_install(legacy)

    def test_unrelated_video_receipt_allows_validate_and_review_ui(self):
        receipt = {'schema_version': 1, 'kind': 'silent-video-verification',
                   'verified': True, 'path': 'clip.webm'}
        hatch.atomic(self.home / 'receipt.json', receipt)
        desk = self.home / 'desk'
        for command, flags in [('validate', []), ('review-ui', ['--destination', str(desk)])]:
            result = subprocess.run([sys.executable, hatch.__file__, command, '--run-dir', str(self.root), *flags],
                                    capture_output=True, text=True, encoding='utf-8')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn('onion_skin', hatch.read(self.root / 'qa/review.json'))
        self.assertTrue((desk / 'review.html').is_file())
        self.assertFalse((desk / 'onion-skin').exists())
        self.assertEqual(hatch.read(self.home / 'receipt.json'), receipt)

    def test_unrelated_receipts_allow_preview_output(self):
        for name, fields in [('receipt.json', {'schema_version': 2, 'run_id': 'other', 'artifacts': {}}),
                             ('export-receipt.json', {'schema_version': 1, 'profile_sha256': '0' * 64})]:
            marker = self.home / name
            for content in ('', '{}', '[]', json.dumps(dict(fields, files={'clip.webm': '0' * 64}))):
                with self.subTest(name=name, content=content):
                    marker.write_text(content, encoding='utf-8')
                    onion.new_destination(self.home / 'preview', self.root / 'frames')
            marker.unlink()
        pet_marker = self.home / 'pet.json'
        for content in ('', '{}', '[]', json.dumps({'id': 'fox', 'spritesheetPath': 'other.png'}),
                        json.dumps({'id': 'fox', 'spritesheetPath': 'spritesheet.webp'})):
            with self.subTest(name='pet.json', content=content):
                pet_marker.write_text(content, encoding='utf-8')
                onion.new_destination(self.home / 'preview', self.root / 'frames')
        pet_marker.unlink()

    def test_oversized_receipt_checks_for_delivery_files(self):
        marker = self.home / 'export-receipt.json'
        marker.write_text('unrelated', encoding='utf-8')
        with mock.patch.object(onion, 'MAX_RECEIPT_BYTES', 4):
            onion.check_output(self.home / 'preview')
            for name in ('profile.json', 'animation.json'):
                (self.home / name).touch()
            with self.assertRaisesRegex(ValueError, 'outside'):
                onion.check_output(self.home / 'preview')
        for name in ('export-receipt.json', 'profile.json', 'animation.json'):
            (self.home / name).unlink()
        pet = self.home / 'pet.json'
        pet.write_text('unrelated', encoding='utf-8')
        with mock.patch.object(onion, 'MAX_RECEIPT_BYTES', 4):
            onion.check_output(self.home / 'preview')
            (self.home / 'spritesheet.webp').touch()
            with self.assertRaisesRegex(ValueError, 'outside'):
                onion.check_output(self.home / 'preview')

    def test_package_receipt_alone_protects_resolved_destinations(self):
        package = self.home / 'package'
        record_fixture_review(self.root, self.data)
        hatch.package(self.root, self.data, package)
        (package / 'export-receipt.json').unlink()
        output = self.home / 'unused/../package/extra'
        with self.assertRaisesRegex(ValueError, 'outside'):
            onion.new_destination(output, self.root / 'frames')

    def test_standalone_previews_reject_hatch_run_destinations(self):
        output = self.root / 'final/extra'
        code, result = self.run_cli('--frames', self.root / 'frames/rest', '--output', output)
        self.assertEqual(code, 1)
        self.assertIn('outside the Hatch run', result['error'])
        self.assertFalse(output.exists())
        hatch.require_valid(self.root, self.data)

    def test_review_desk_with_onion_skin_rejects_hatch_run_destinations(self):
        output = self.root / 'annotations/desk'
        with self.assertRaisesRegex(ValueError, 'outside the Hatch run'):
            build_review(self.root, self.data, output, onion_skin=True)
        self.assertFalse(output.exists())
        hatch.require_valid(self.root, self.data)

    def test_inspection_does_not_follow_a_linked_preview_root(self):
        alias = self.home / 'alias'
        try:
            alias.symlink_to(self.root / 'frames', target_is_directory=True)
        except OSError as exc:
            self.skipTest(f'cannot create symlinks: {exc}')
        code, result = self.inspect('review.json', '--frames-root', str(alias), '--onion-skin')
        self.assertEqual(code, 0)
        for state in result['onion_skin']['states'].values():
            self.assertIn('stable regular file', state['skipped'])
        self.assertFalse(list((self.home / 'review-onion-skin').rglob('*.png')))

    def test_inspection_toggle_keeps_reporting_broken_states(self):
        (self.root / 'frames/jump/02.png').unlink()
        code, result = self.inspect('review.json', '--onion-skin')
        self.assertEqual(code, 1)
        self.assertIn('expected exactly indexed', result['onion_skin']['states']['jump']['skipped'])
        self.assertIn('previews', result['onion_skin']['states']['rest'])
        self.assertFalse((self.home / 'review-onion-skin/jump').exists())

    def test_inspection_report_survives_preview_rename_failure(self):
        for expected_code in (0, 1):
            with self.subTest(expected_code=expected_code):
                if expected_code:
                    (self.root / 'frames/jump/02.png').unlink()
                code, plain = self.inspect('plain.json')
                self.assertEqual(code, expected_code)
                destination = self.home / 'review-onion-skin'
                error = OSError(errno.EINVAL, 'Invalid argument', str(destination))
                with mock.patch('atomic_publish._rename_no_replace', side_effect=error) as rename:
                    code, result = self.inspect('review.json', '--onion-skin')
                rename.assert_called_once()
                self.assertEqual(code, expected_code)
                self.assertEqual(result.pop('onion_skin'), {'folder': None, 'states': {}, 'error': 'Invalid argument'})
                self.assertEqual(result, plain)
                self.assertFalse(destination.exists())
                self.assertEqual(list(self.home.glob('.onion-skin-*')), [])

    def test_inspection_report_survives_partial_preview_write_on_full_disk(self):
        _, plain = self.inspect('plain.json')
        save = Image.Image.save

        def save_until_full(image, path, *args, **kwargs):
            if Path(path).name == '01.png':
                self.assertTrue(Path(path).with_name('00.png').is_file())
                Path(path).write_bytes(b'partial')
                raise OSError(errno.ENOSPC, 'No space left on device', str(path))
            return save(image, path, *args, **kwargs)

        with mock.patch.object(Image.Image, 'save', autospec=True, side_effect=save_until_full) as write:
            code, result = self.inspect('review.json', '--onion-skin')
        self.assertEqual(write.call_count, 2)
        self.assertEqual(code, 0)
        self.assertEqual(result.pop('onion_skin'), {'folder': None, 'states': {}, 'error': 'No space left on device'})
        self.assertEqual(result, plain)
        self.assertFalse((self.home / 'review-onion-skin').exists())
        self.assertEqual(list(self.home.glob('.onion-skin-*')), [])

    def test_inspection_report_survives_full_disk_on_primary_json_write(self):
        _, plain = self.inspect('plain.json')
        for phase in ('write', 'fsync'):
            with self.subTest(phase=phase):
                report_name = f'review-{phase}.json'
                destination = self.home / f'review-{phase}-onion-skin'
                real_open, real_fsync = Path.open, os.fsync
                saved_pngs, enospc_hits = [0], [0]
                real_save = Image.Image.save

                def count_save(image, path, *args, **kwargs):
                    result = real_save(image, path, *args, **kwargs)
                    saved_pngs[0] += 1
                    return result

                def previews_present():
                    return destination.exists() or any(self.home.glob('.onion-skin-*'))

                def quota_open(path, mode='r', *args, **kwargs):
                    if phase == 'write' and 'w' in mode and path.name.startswith(report_name) and previews_present():
                        self.assertEqual(saved_pngs[0], 6)
                        self.assertFalse(destination.exists())
                        stream = real_open(path, mode, *args, **kwargs)

                        class FullStream:
                            def __enter__(self):
                                return self

                            def __exit__(self, exc_type, exc, tb):
                                return stream.__exit__(exc_type, exc, tb)

                            def write(self, data):
                                stream.write(data[:16])
                                stream.flush()
                                enospc_hits[0] += 1
                                raise OSError(errno.ENOSPC, 'No space left on device', str(path))

                            def __getattr__(self, name):
                                return getattr(stream, name)

                        return FullStream()
                    return real_open(path, mode, *args, **kwargs)

                def quota_fsync(fd):
                    if phase == 'fsync' and saved_pngs[0] == 6 and previews_present():
                        self.assertFalse(destination.exists())
                        enospc_hits[0] += 1
                        raise OSError(errno.ENOSPC, 'No space left on device')
                    return real_fsync(fd)

                with mock.patch.object(Image.Image, 'save', autospec=True, side_effect=count_save), \
                        mock.patch.object(Path, 'open', autospec=True, side_effect=quota_open), \
                        mock.patch('os.fsync', side_effect=quota_fsync), \
                        mock.patch('atomic_publish._rename_no_replace',
                                   wraps=__import__('atomic_publish')._rename_no_replace) as rename:
                    code, result = self.inspect(report_name, '--onion-skin')
                self.assertEqual(saved_pngs[0], 6)
                self.assertEqual(enospc_hits[0], 1)
                rename.assert_not_called()
                self.assertEqual(code, 0)
                self.assertEqual(result.pop('onion_skin'),
                                 {'folder': None, 'states': {}, 'error': 'No space left on device'})
                self.assertEqual(result, plain)
                self.assertFalse(destination.exists())
                self.assertEqual(list(self.home.glob('.onion-skin-*')), [])
                self.assertEqual(list(self.home.glob(report_name + '.*.tmp')), [])

    def test_existing_preview_folder_stops_before_the_report_changes(self):
        self.inspect('review.json', '--onion-skin')
        report = (self.home / 'review.json').read_bytes()
        with mock.patch.object(sys, 'argv', ['inspect_frames.py', '--frames-root', str(self.root / 'frames'), '--json-out',
                                             str(self.home / 'review.json'), '--onion-skin']), \
                contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
            inspect_frames.main()
        self.assertEqual(stop.exception.code, 2)
        self.assertIn('already exists', err.getvalue())
        self.assertEqual((self.home / 'review.json').read_bytes(), report)

    def test_review_desk_toggle_is_optional_and_outside_reviewed_artifacts(self):
        artifacts = hatch.artifact_hashes(self.root)
        plain = build_review(self.root, self.data, self.home / 'plain')
        self.assertFalse((self.home / 'plain/onion-skin').exists())
        self.assertNotIn('"onion_skin"', Path(plain['review_ui']).read_text(encoding='utf-8'))
        command = [sys.executable, str(Path(onion.__file__).with_name('hatch.py')), 'review-ui', '--run-dir', str(self.root),
                   '--destination', str(self.home / 'desk'), '--onion-skin']
        result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"onion_skin"', (self.home / 'desk/review.html').read_text(encoding='utf-8'))
        self.assertTrue((self.home / 'desk/onion-skin/rest/02.png').is_file())
        for name in ('review-template.json', 'animation.json', 'export-receipt.json'):
            self.assertEqual((self.home / 'desk' / name).read_bytes(), (self.home / 'plain' / name).read_bytes(), name)
        self.assertEqual(hatch.artifact_hashes(self.root), artifacts)

    def test_review_desk_survives_preview_rename_failure(self):
        plain = build_review(self.root, self.data, self.home / 'plain')
        destination = self.home / 'desk'
        error = OSError(f'Cannot publish {destination / "onion-skin"}')
        with mock.patch('atomic_publish._rename_no_replace', side_effect=error) as rename:
            result = build_review(self.root, self.data, destination, onion_skin=True)
        rename.assert_called_once()

        def review_data(review):
            html = Path(review['review_ui']).read_text(encoding='utf-8')
            return json.loads(html.split('const data=', 1)[1].split(', template=data.template;', 1)[0])

        payload = review_data(result)
        self.assertEqual(payload.pop('onion_skin'), {'folder': None, 'states': {}, 'error': 'OSError'})
        self.assertEqual(payload, review_data(plain))
        for name in ('review-template.json', 'animation.json', 'export-receipt.json'):
            self.assertEqual((destination / name).read_bytes(), (self.home / 'plain' / name).read_bytes(), name)
        self.assertFalse((destination / 'onion-skin').exists())
        self.assertEqual(list(destination.glob('.onion-skin-*')), [])

    def test_review_desk_survives_full_disk_on_primary_html_write(self):
        plain = build_review(self.root, self.data, self.home / 'plain')
        destination = self.home / 'desk'
        previews = destination / 'onion-skin'
        real_open, real_save = Path.open, Image.Image.save
        saved_pngs, enospc_hits = [0], [0]

        def count_save(image, path, *args, **kwargs):
            result = real_save(image, path, *args, **kwargs)
            if '.onion-skin-' in str(path):
                saved_pngs[0] += 1
            return result

        def previews_present():
            return previews.exists() or any(destination.glob('.onion-skin-*'))

        def quota_open(path, mode='r', *args, **kwargs):
            if 'w' in mode and path.parent == destination and path.name.startswith('review.html') and previews_present():
                self.assertEqual(saved_pngs[0], 6)
                self.assertFalse(previews.exists())
                stream = real_open(path, mode, *args, **kwargs)

                class FullStream:
                    def __enter__(self):
                        return self

                    def __exit__(self, exc_type, exc, tb):
                        return stream.__exit__(exc_type, exc, tb)

                    def write(self, data):
                        stream.write(data[:16])
                        stream.flush()
                        enospc_hits[0] += 1
                        raise OSError(errno.ENOSPC, 'No space left on device', str(path))

                    def __getattr__(self, name):
                        return getattr(stream, name)

                return FullStream()
            return real_open(path, mode, *args, **kwargs)

        with mock.patch.object(Image.Image, 'save', autospec=True, side_effect=count_save), \
                mock.patch.object(Path, 'open', autospec=True, side_effect=quota_open), \
                mock.patch('atomic_publish._rename_no_replace',
                           wraps=__import__('atomic_publish')._rename_no_replace) as rename:
            result = build_review(self.root, self.data, destination, onion_skin=True)

        self.assertEqual(saved_pngs[0], 6)
        self.assertEqual(enospc_hits[0], 1)
        rename.assert_not_called()

        def review_data(review):
            html = Path(review['review_ui']).read_text(encoding='utf-8')
            return json.loads(html.split('const data=', 1)[1].split(', template=data.template;', 1)[0])

        payload = review_data(result)
        self.assertEqual(payload.pop('onion_skin'), {'folder': None, 'states': {}, 'error': 'No space left on device'})
        self.assertEqual(payload, review_data(plain))
        for name in ('review-template.json', 'animation.json', 'export-receipt.json'):
            self.assertEqual((destination / name).read_bytes(), (self.home / 'plain' / name).read_bytes(), name)
        self.assertFalse(previews.exists())
        self.assertEqual(list(destination.glob('.onion-skin-*')), [])
        self.assertEqual(list(destination.glob('review.html.*.tmp')), [])

    @unittest.skipUnless(importlib.util.find_spec('playwright'), 'Playwright is optional')
    def test_review_desk_slider_steps_through_previews(self):
        from browser_runtime import launch_chromium
        from playwright.sync_api import sync_playwright
        build_review(self.root, self.data, self.home / 'desk', onion_skin=True)
        with mock.patch('atomic_publish._rename_no_replace', side_effect=OSError(errno.EINVAL, 'Invalid argument')):
            build_review(self.root, self.data, self.home / 'desk-without-previews', onion_skin=True)
        with sync_playwright() as runtime:
            browser = launch_chromium(runtime)
            try:
                page, errors = browser.new_page(), []
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.goto((self.home / 'desk/review.html').as_uri())
                skin = page.locator('fieldset:not([hidden]) .onion-skin')
                skin.locator('summary').click()
                self.assertEqual(skin.locator('img').get_attribute('src'), 'onion-skin/rest/00.png')
                skin.locator('input[type=range]').press('ArrowRight')
                image = skin.locator('img')
                self.assertEqual(image.get_attribute('src'), 'onion-skin/rest/01.png')
                image.evaluate('image => image.decode()')
                self.assertEqual(image.evaluate('image => [image.naturalWidth, image.naturalHeight]'), [96, 96])

                page.goto((self.home / 'desk-without-previews/review.html').as_uri())
                notice = page.get_by_role('status').filter(has_text='Onion-skin previews could not be saved.')
                self.assertEqual(notice.inner_text(), 'Onion-skin previews could not be saved. Invalid argument')
                self.assertTrue(page.get_by_role('button', name='Download bound review JSON').is_visible())
                self.assertEqual(page.locator('fieldset .onion-skin').count(), 0)
                self.assertEqual(errors, [])
            finally:
                browser.close()


if __name__ == '__main__':
    unittest.main()
