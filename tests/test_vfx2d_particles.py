"""Seeded particle strips: clear borders and endings, repeatability, palettes and hostile input."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from PIL import Image, ImageChops, __version__ as PILLOW_VERSION

import vfx2d_particles
from vfx2d_particles import EFFECTS, main, render_strip, write_strip

NAMES = ('dust_puff', 'impact_sparks', 'magic_sparkles', 'smoke_wisp', 'speed_lines')


def cells(strip, record):
    width, height = record['cell_width'], record['cell_height']
    return [strip.crop((index * width, 0, (index + 1) * width, height)) for index in range(record['frames'])]


def coverage(image):
    return sum(image.getchannel('A').tobytes()) / 255


def pixels(image):
    data = image.tobytes()
    return [tuple(data[at:at + 4]) for at in range(0, len(data), 4)]


def rgb(color):
    return tuple(bytes.fromhex(color[1:]))


class StripTests(unittest.TestCase):
    def each(self, *, seeds=range(4),
             shapes=(((64, 64), 8), ((192, 208), 8), ((32, 32), 64), ((300, 40), 6), ((32, 200), 2))):
        for effect in NAMES:
            for seed in seeds:
                for cell, frames in shapes:
                    with self.subTest(effect=effect, seed=seed, cell=cell, frames=frames):
                        strip, record = render_strip(effect, seed=seed, cell=cell, frames=frames)
                        yield strip, record, cells(strip, record)

    def test_the_five_requested_effects_exist(self):
        self.assertEqual(tuple(EFFECTS), NAMES)

    def test_strip_is_one_row_of_rgba_cells(self):
        for strip, record, _ in self.each(seeds=[0]):
            self.assertEqual((strip.mode, strip.size),
                             ('RGBA', (record['cell_width'] * record['frames'], record['cell_height'])))

    def test_every_cell_keeps_its_margin_clear(self):
        for _, record, frames in self.each():
            # Rounding to subpixels and a drawn outline can each reach a fraction past the fitted edge.
            keep = record['margin'] - 1
            self.assertEqual(record['margin'], max(2, min(frames[0].size) // 16))
            for frame in frames[:-1]:
                left, top, right, bottom = frame.getchannel('A').getbbox()
                self.assertGreaterEqual(min(left, top, frame.width - right, frame.height - bottom), keep)

    def test_only_the_last_frame_is_clear(self):
        for _, _, frames in self.each():
            self.assertIsNone(frames[-1].getbbox())
            for frame in frames[:-1]:
                self.assertIsNotNone(frame.getchannel('A').getbbox())

    def test_effects_die_away_instead_of_vanishing(self):
        for _, _, frames in self.each(seeds=range(8), shapes=[((64, 64), 8), ((192, 208), 12)]):
            amounts = [coverage(frame) for frame in frames]
            self.assertLess(amounts[-2], .25 * max(amounts))
            self.assertGreater(amounts[-3], amounts[-2])
            self.assertGreater(amounts[0], .1 * max(amounts))

    def test_smoke_and_dust_turn_translucent(self):
        for effect, start, end in (('smoke_wisp', 230, 126), ('dust_puff', 255, 151)):
            peaks = [frame.getchannel('A').getextrema()[1] for frame in cells(*render_strip(effect, frames=33))]
            self.assertEqual(peaks[0], start)
            self.assertEqual(peaks, sorted(peaks, reverse=True))
            self.assertAlmostEqual(peaks[-4], end, delta=2)    # 29/32 of the way

    def test_effects_fill_their_cell(self):
        for _, record, frames in self.each(seeds=range(8), shapes=[((64, 64), 16), ((192, 208), 8)]):
            boxes = [frame.getbbox() for frame in frames[:-1]]
            spans = (max(box[2] for box in boxes) - min(box[0] for box in boxes),
                     max(box[3] for box in boxes) - min(box[1] for box in boxes))
            self.assertGreater(max(span / side for span, side in zip(spans, frames[0].size)), .65)

    def test_clear_pixels_hold_no_hidden_color(self):
        for strip, _, _ in self.each(shapes=[((64, 64), 32)]):
            self.assertEqual({pixel for pixel in pixels(strip) if pixel[3] == 0}, {(0, 0, 0, 0)})

    def test_ground_effects_start_at_the_anchor(self):
        for effect, rise in (('dust_puff', 1), ('smoke_wisp', 8)):    # the newest smoke has already risen a little
            strip, record = render_strip(effect, cell=(192, 208))
            self.assertEqual(record['anchor'], [96, 208 - record['margin']])
            left, _, right, bottom = cells(strip, record)[0].getbbox()
            self.assertAlmostEqual(bottom, record['anchor'][1], delta=rise)
            self.assertLess(left, 96)
            self.assertGreater(right, 96)

    def test_centered_effects_use_the_cell_center(self):
        for effect in ('impact_sparks', 'magic_sparkles', 'speed_lines'):
            for cell in ((301, 41), (41, 301)):
                with self.subTest(effect=effect, cell=cell):
                    strip, record = render_strip(effect, cell=cell)
                    self.assertEqual(record['anchor'], [side / 2 for side in cell])
                    if effect == 'impact_sparks':
                        # The first frame's flash is drawn over the impact point.
                        self.assertEqual(strip.getpixel(tuple(side // 2 for side in cell))[3], 255)

    def test_impact_shapes_keep_their_proportions_in_narrow_cells(self):
        for cell in ((300, 40), (40, 300)):
            with self.subTest(cell=cell):
                first = cells(*render_strip('impact_sparks', cell=cell))[0]
                left, top, right, bottom = first.getchannel('A').getbbox()
                self.assertAlmostEqual((right - left) / (bottom - top), 1, delta=.35)

    def test_smoke_keeps_moving(self):
        for seed in range(8):
            masks = [frame.getchannel('A') for frame in cells(*render_strip('smoke_wisp', seed=seed))]
            for index, (first, second) in enumerate(zip(masks[:-2], masks[1:-1])):
                with self.subTest(seed=seed, frame=index):
                    change = sum(ImageChops.difference(first, second).tobytes())
                    combined = sum(ImageChops.lighter(first, second).tobytes())
                    self.assertGreater(change, .2 * combined)

    def test_speed_lines_move_left_after_the_last_line_appears(self):
        for seed in range(4):
            with self.subTest(seed=seed):
                frames = cells(*render_strip('speed_lines', seed=seed, frames=17))
                # Start just after 30% of the strip and omit the clear last frame.
                right_edges = [frame.getchannel('A').getbbox()[2] for frame in frames[5:-1]]
                self.assertEqual(right_edges, sorted(right_edges, reverse=True))
                self.assertLess(right_edges[-1], right_edges[0])

    def test_dust_never_goes_below_the_ground(self):
        for seed in range(20):
            strip, record = render_strip('dust_puff', seed=seed)
            self.assertLessEqual(strip.getbbox()[3], record['anchor'][1] + 1)

    def test_shape_does_not_depend_on_frame_count(self):
        """Doubling the frame rate keeps the frames in between where they were."""
        for effect in NAMES:
            coarse, fine = (cells(*render_strip(effect, seed=5, cell=(64, 64), frames=frames)) for frames in (9, 17))
            for index in range(9):
                self.assertEqual(coarse[index].tobytes(), fine[2 * index].tobytes(), (effect, index))


class RepeatTests(unittest.TestCase):
    def test_skill_reference_map_links_to_the_particle_guide(self):
        skill = (ROOT / 'SKILL.md').read_text(encoding='utf-8')
        reference_map = skill.split('## Reference map\n', 1)[1].split('\n## ', 1)[0]
        self.assertIn('](references/vfx2d-particles.md)', reference_map)
        self.assertTrue((ROOT / 'references/vfx2d-particles.md').is_file())

    def test_same_seed_same_file_in_another_process(self):
        with tempfile.TemporaryDirectory() as folder:
            for effect in NAMES:
                records = [write_strip(Path(folder) / f'{effect}-here', effect, seed=11, cell=(64, 64))]
                for hash_seed in '1', '2':
                    output = Path(folder) / f'{effect}-{hash_seed}'
                    done = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'vfx2d_particles.py'), '--effect', effect,
                                           '--seed', '11', '--cell', '64x64', '--output', str(output)],
                                          env={**os.environ, 'PYTHONHASHSEED': hash_seed}, capture_output=True, text=True)
                    self.assertEqual((done.returncode, done.stderr), (0, ''))
                    record = json.loads(done.stdout)
                    self.assertTrue(record.pop('ok'))
                    self.assertEqual(record.get('pillow'), PILLOW_VERSION)
                    records.append(record)
                    self.assertEqual(json.loads((output / 'strip.json').read_text(encoding='utf-8')), record)
                    data = (output / 'strip.png').read_bytes()
                    self.assertEqual(hashlib.sha256(data).hexdigest(), record['image']['sha256'])
                    with Image.open(io.BytesIO(data)) as image:
                        self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(), record['image']['pixels_sha256'])
                self.assertEqual(records[1:], records[:1] * 2)

    def test_seed_help_mentions_the_pillow_build(self):
        done = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'vfx2d_particles.py'), '--help'],
                              capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stderr), (0, ''))
        help_text = ' '.join(done.stdout.split())
        seed_help = help_text.rsplit('--seed SEED', 1)[-1].split('--cell', 1)[0]
        self.assertIn('with the same Pillow build', seed_help)

    def test_other_seeds_and_the_global_generator(self):
        for effect in NAMES:
            strips = {render_strip(effect, seed=seed, cell=(64, 64))[0].tobytes() for seed in (0, 1, 2, 2 ** 63 - 1)}
            self.assertEqual(len(strips), 4)
        with mock.patch('random.random', side_effect=AssertionError('shared generator used')):
            render_strip('dust_puff', cell=(64, 64))


class PaletteTests(unittest.TestCase):
    def test_one_color_paints_everything_even_at_soft_edges(self):
        for effect in NAMES:
            strip, record = render_strip(effect, cell=(64, 64), palette=['#12ABef'])
            self.assertEqual(record['palette'], ['#12abef'])
            solid = {pixel[:3] for pixel in pixels(strip) if pixel[3] >= 128}
            self.assertEqual(solid, {rgb('#12abef')})
            for pixel in pixels(strip):
                if 16 <= pixel[3] < 128:
                    # Eight-bit compositing of overlapping soft edges can be off by a step or two.
                    self.assertLessEqual(max(abs(a - b) for a, b in zip(pixel, rgb('#12abef'))), 2)

    def test_defaults_and_custom_colors_show_up(self):
        for effect in NAMES:
            for palette in (None, ('#ff0000', '#00ff00', '#0000ff')):
                strip, record = render_strip(effect, palette=palette)
                found = {pixel[:3] for pixel in pixels(strip) if pixel[3]}
                self.assertEqual(record['palette'], list(palette or EFFECTS[effect].palette))
                self.assertLessEqual({rgb(color) for color in record['palette']}, found, effect)


class HostileInputTests(unittest.TestCase):
    def test_bad_settings_are_refused_before_drawing(self):
        bad = [dict(effect=value) for value in ('fire', '', None, 3, ['dust_puff'])]
        bad += [dict(seed=value) for value in (-1, 2 ** 63, 1.0, True, '7', None, float('nan'))]
        bad += [dict(frames=value) for value in (-1, 0, 1, 65, 8.0, True, '8', None)]
        bad += [dict(cell=value) for value in ((31, 64), (64, 31), (1025, 64), (0, 0), (-64, -64), (64.0, 64), (64, True),
                                               (64,), (64, 64, 64), '64', 64, None, (10 ** 30, 64))]
        bad += [dict(cell=(1024, 1024), frames=2), dict(cell=(192, 208), frames=51)]
        bad += [dict(palette=value) for value in ([], '#ffffff', ['#fff'], ['ffffff'], ['#ffffff\n'], ['#ggffff'], ['red'],
                                                  [None], [(1, 2, 3)], ['#ffffff'] * 9, 5, ['#fffffff'], ['#\uff11\uff11ffff'])]
        with mock.patch.object(Image, 'new', side_effect=AssertionError('drawing started')):
            for options in bad:
                with self.subTest(**options), self.assertRaises(ValueError):
                    render_strip(**{'effect': 'dust_puff', **options})

    def test_the_largest_strip_is_accepted(self):
        strip, _ = render_strip('impact_sparks', cell=(192, 208), frames=50)
        self.assertLessEqual(strip.width * strip.height, vfx2d_particles.MAX_SOURCE_PIXELS)

    def run_main(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(arguments))
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_command_line_refusals_leave_nothing_behind(self):
        with tempfile.TemporaryDirectory() as folder:
            output = str(Path(folder) / 'new')
            for code, arguments in ((2, ['--effect', 'fire']), (2, ['--cell', '64']), (2, ['--cell', '64x64x64']),
                                    (2, ['--cell', '-64x64']), (2, ['--cell', '9' * 5000 + 'x64']),
                                    (2, ['--seed', '9' * 5000]), (2, ['--frames', 'nan']), (1, ['--cell', '99999x99999']), (1, ['--seed', '-1']),
                                    (1, ['--frames', '1000000000']), (1, ['--palette', '']), (1, ['--palette', '#ffffff,']),
                                    (1, ['--palette', ','.join(['#ffffff'] * 1000)])):
                with self.subTest(arguments=[value[:20] for value in arguments]):
                    got, out, err = self.run_main('--effect', 'dust_puff', '--output', output, *arguments)
                    self.assertEqual((got, out), (code, ''))
                    if code == 1:
                        self.assertFalse(json.loads(err)['ok'])
                    self.assertEqual(os.listdir(folder), [])

    def test_existing_output_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            taken = Path(folder) / 'taken'
            taken.mkdir()
            blocker = Path(folder) / 'file'
            blocker.write_bytes(b'keep')
            for output in (taken, blocker, blocker / 'below', blocker / '..' / 'strip'):
                code, out, err = self.run_main('--effect', 'dust_puff', '--cell', '64x64', '--output', str(output))
                self.assertEqual((code, out), (1, ''))
                self.assertFalse(json.loads(err)['ok'])
            self.assertEqual((sorted(os.listdir(folder)), os.listdir(taken), blocker.read_bytes()),
                             (['file', 'taken'], [], b'keep'))

    def test_nul_in_output_path_is_refused_before_rendering(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for target in (root / 'landing\0extra', root / 'new' / 'landing\0extra',
                           root / 'parent\0extra' / 'landing'):
                with self.subTest(target=target.name), mock.patch.object(vfx2d_particles, 'render_strip') as draw:
                    with self.assertRaisesRegex(ValueError, 'NUL'):
                        write_strip(target, 'dust_puff')
                    draw.assert_not_called()
            self.assertEqual(list(root.iterdir()), [])

    def assert_empty_wrapper(self, parent):
        wrappers = list(parent.glob('.vfx2d-*'))
        self.assertEqual(len(wrappers), 1)
        self.assertEqual(list(wrappers[0].iterdir()), [])

    def test_a_folder_that_appears_meanwhile_is_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'late'
            draw = render_strip

            def slow(*args, **options):
                target.mkdir()
                return draw(*args, **options)
            with mock.patch.object(vfx2d_particles, 'render_strip', slow), self.assertRaises(OSError):
                write_strip(target, 'dust_puff', cell=(64, 64))
            self.assertEqual(os.listdir(target), [])
            self.assert_empty_wrapper(target.parent)

    def test_output_ancestor_is_pinned_during_rendering(self):
        for suffix in ((), ('effects',), ('effects', 'dust')):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as folder:
                root = Path(folder).resolve()
                ancestor = root / 'work'
                ancestor.mkdir()
                moved = root / 'original-work'
                target = ancestor.joinpath(*suffix, 'landing')

                def draw(*args, **options):
                    if os.name == 'nt':
                        with self.assertRaises(OSError):
                            ancestor.rename(moved)
                    else:
                        ancestor.rename(moved)
                        ancestor.mkdir()
                    return render_strip(*args, **options)

                with mock.patch.object(vfx2d_particles, 'render_strip', draw):
                    if os.name == 'nt':
                        write_strip(target, 'dust_puff', cell=(64, 64))
                        self.assertFalse(moved.exists())
                        self.assertEqual(sorted(path.name for path in target.iterdir()), ['strip.json', 'strip.png'])
                    else:
                        with self.assertRaises(OSError):
                            write_strip(target, 'dust_puff', cell=(64, 64))
                        self.assertEqual(list(ancestor.iterdir()), [])
                        self.assertEqual(list(moved.iterdir()), [])

    @unittest.skipUnless(os.name == 'posix', 'requires directory symlinks without special permissions')
    def test_a_missing_parent_that_becomes_a_symlink_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            foreign = root / 'elsewhere'
            foreign.mkdir()
            parent = root / 'effects'

            def draw(*args, **options):
                parent.symlink_to(foreign, target_is_directory=True)
                return render_strip(*args, **options)

            with mock.patch.object(vfx2d_particles, 'render_strip', draw), self.assertRaises(OSError):
                write_strip(parent / 'dust' / 'landing', 'dust_puff', cell=(64, 64))
            self.assertTrue(parent.is_symlink())
            self.assertEqual(list(foreign.iterdir()), [])

    @unittest.skipUnless(os.name == 'posix', 'Windows prevents moves of pinned directories')
    def test_missing_parents_are_created_inside_the_pinned_ancestor(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            ancestor = root / 'work'
            ancestor.mkdir()
            moved = root / 'original-work'
            target = ancestor / 'effects' / 'dust' / 'landing'
            mkdir = os.mkdir

            def move_before_create(path, *args, **kwargs):
                if Path(path).name == 'effects':
                    ancestor.rename(moved)
                    mkdir(ancestor)
                return mkdir(path, *args, **kwargs)

            with mock.patch.object(os, 'mkdir', move_before_create), mock.patch.object(
                    os, 'supports_dir_fd', os.supports_dir_fd | {move_before_create}):
                record = write_strip(target, 'dust_puff', cell=(64, 64))
            self.assertEqual(list(ancestor.iterdir()), [])
            output = moved / target.relative_to(ancestor)
            self.assertEqual(sorted(path.name for path in output.iterdir()), ['strip.json', 'strip.png'])
            self.assertEqual(json.loads((output / 'strip.json').read_bytes()), record)

    def test_publication_stays_with_the_pinned_parent_and_stage(self):
        for move_parent in (True, False):
            with self.subTest(move_parent=move_parent), tempfile.TemporaryDirectory() as folder:
                root = Path(folder).resolve()
                parent = root / 'parent'
                parent.mkdir()
                target = parent / 'landing'
                moved = root / 'moved'
                real_open = io.open
                marker = None
                swapped = False

                def replace_before_second_write(file, mode, *args, **kwargs):
                    nonlocal marker, swapped
                    if Path(file).name == 'strip.json' and mode in ('wb', 'xb'):
                        wrapper = next(parent.glob('.vfx2d-*'))
                        original = parent if move_parent else wrapper
                        swapped = True
                        if os.name == 'nt':
                            with self.assertRaises(OSError):
                                original.rename(moved)
                        else:
                            original.rename(moved)
                            original.mkdir()
                            replacement = original / wrapper.name if move_parent else original
                            replacement.mkdir(exist_ok=True)
                            marker = replacement / 'user-data'
                            marker.write_text('keep', encoding='utf-8')
                    return real_open(file, mode, *args, **kwargs)

                with mock.patch.object(io, 'open', side_effect=replace_before_second_write):
                    record = write_strip(target, 'dust_puff', cell=(64, 64))
                self.assertTrue(swapped)
                if os.name == 'nt':
                    self.assertFalse(moved.exists())
                    self.assert_empty_wrapper(parent)
                else:
                    self.assertEqual(marker.read_text(encoding='utf-8'), 'keep')
                    if move_parent:
                        self.assertFalse(target.exists())
                        target = moved / target.name
                        self.assert_empty_wrapper(moved)
                    else:
                        self.assertEqual(list(moved.iterdir()), [])
                self.assertEqual(sorted(path.name for path in target.iterdir()), ['strip.json', 'strip.png'])
                self.assertEqual(json.loads((target / 'strip.json').read_bytes()), record)
                self.assertEqual(hashlib.sha256((target / 'strip.png').read_bytes()).hexdigest(),
                                 record['image']['sha256'])

    def test_a_failed_write_leaves_no_partial_output(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'new'
            real_open = io.open

            def fail_second_write(file, mode, *args, **kwargs):
                if Path(file).name == 'strip.json' and mode in ('wb', 'xb'):
                    raise OSError('disk full')
                return real_open(file, mode, *args, **kwargs)

            with mock.patch.object(io, 'open', side_effect=fail_second_write), self.assertRaisesRegex(OSError, 'disk full'):
                write_strip(target, 'dust_puff', cell=(64, 64))
            self.assertFalse(target.exists())
            self.assert_empty_wrapper(target.parent)

    def test_a_staged_file_with_wrong_bytes_is_not_published(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'new' / 'strip'
            real_open = io.open

            def change_readback(file, mode, *args, **kwargs):
                if Path(file).name == 'strip.png' and mode == 'rb':
                    return io.BytesIO(b'wrong bytes')
                return real_open(file, mode, *args, **kwargs)

            with mock.patch.object(io, 'open', side_effect=change_readback), self.assertRaisesRegex(OSError, 'differs'):
                write_strip(target, 'dust_puff', cell=(64, 64))
            self.assertFalse(target.exists())
            self.assert_empty_wrapper(target.parent)


if __name__ == '__main__':
    unittest.main()
