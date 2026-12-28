"""Exercise the existing 2D effects together on a synthetic sprite."""
from pathlib import Path
from itertools import count
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vfx2d_bubbles import render_bubble
from vfx2d_compositor import composite
from vfx2d_particles import render_strip
from vfx2d_squash import squash


SIZE = (128, 128)
FACTORS = (.75, 1.0, 1.25, .9)
RIM = {'azimuth_deg': 90, 'thickness_px': 3, 'color': '#ffffff', 'strength': 1}
BACKGROUNDS = ((0, 0, 0, 255), (255, 255, 255, 255))


def flatten(image, background):
    return Image.alpha_composite(Image.new('RGBA', image.size, background), image).convert('RGB')


def different(first, second):
    # Flatten onto contrasting opaque backgrounds so hidden transparent RGB cannot
    # count as visible light, while pure-black or pure-white visible layers still differ.
    return any(
        ImageChops.difference(flatten(first, background), flatten(second, background)).getbbox() is not None
        for background in BACKGROUNDS
    )


def compose_frame(cell, sprite, bubble):
    return Image.alpha_composite(Image.alpha_composite(cell, sprite), bubble)


class VfxAcceptanceTests(unittest.TestCase):
    def _make_inputs(self):
        source = Image.new('RGBA', SIZE)
        ImageDraw.Draw(source).ellipse((50, 65, 77, 101), fill=(30, 100, 180, 255))
        _, bubble, _ = render_bubble('Hi!', frame=SIZE, bubble_rect=(12, 8, 78, 42),
                                     speaker_xy=(87, 63), outline=2)
        return source, bubble

    def _assert_frame_layers(self, frame, *, cell, shape, lit, bubble, index,
                             expect_particles, unsquashed_lit=None):
        without_rim = compose_frame(cell, shape, bubble)
        self.assertTrue(different(frame, without_rim), f'rim light in frame {index}')
        without_bubble = Image.alpha_composite(cell, lit)
        self.assertTrue(different(frame, without_bubble), f'bubble in frame {index}')
        if expect_particles:
            without_particles = Image.alpha_composite(lit, bubble)
            self.assertTrue(different(frame, without_particles), f'particles in frame {index}')
        without_sprite = Image.alpha_composite(cell, bubble)
        self.assertTrue(different(frame, without_sprite), f'sprite in frame {index}')
        if unsquashed_lit is not None:
            without_squash = compose_frame(cell, unsquashed_lit, bubble)
            self.assertTrue(different(frame, without_squash), f'squash in frame {index}')

    def test_different_ignores_hidden_transparent_rgb_and_detects_visible_alpha(self):
        empty = Image.new('RGBA', (16, 16), (0, 0, 0, 0))
        hidden_rgb = Image.new('RGBA', (16, 16), (255, 255, 255, 0))
        self.assertFalse(different(empty, hidden_rgb))

        black_pixel = empty.copy()
        black_pixel.putpixel((4, 4), (0, 0, 0, 255))
        self.assertTrue(different(empty, black_pixel))

        white_pixel = empty.copy()
        white_pixel.putpixel((4, 4), (255, 255, 255, 255))
        self.assertTrue(different(empty, white_pixel))

    def test_layer_checks_require_visible_effects_in_finished_frame(self):
        source, bubble = self._make_inputs()
        particles, _ = render_strip('dust_puff', seed=7, cell=SIZE, frames=len(FACTORS))
        shape = squash(source, FACTORS[0], pivot_xy=(64, 102))
        lit, _ = composite(shape, rim=RIM)
        unsquashed_lit, _ = composite(source, rim=RIM)
        cell = particles.crop((0, 0, SIZE[0], SIZE[1]))

        valid_frame = compose_frame(cell, lit, bubble)
        self._assert_frame_layers(
            valid_frame, cell=cell, shape=shape, lit=lit, bubble=bubble,
            index=0, expect_particles=True, unsquashed_lit=unsquashed_lit,
        )

        unlit_frame = compose_frame(cell, shape, bubble)
        with self.assertRaisesRegex(AssertionError, 'rim light in frame 0'):
            self._assert_frame_layers(
                unlit_frame, cell=cell, shape=shape, lit=lit, bubble=bubble,
                index=0, expect_particles=True, unsquashed_lit=unsquashed_lit,
            )

        hidden_rim = unlit_frame.copy()
        self.assertEqual(hidden_rim.getpixel((0, 0))[3], 0)
        hidden_rim.putpixel((0, 0), (255, 255, 255, 0))
        with self.assertRaisesRegex(AssertionError, 'rim light in frame 0'):
            self._assert_frame_layers(
                hidden_rim, cell=cell, shape=shape, lit=lit, bubble=bubble,
                index=0, expect_particles=True, unsquashed_lit=unsquashed_lit,
            )

        occluding_bubble = bubble.copy()
        ImageDraw.Draw(occluding_bubble).rectangle((40, 55, 88, 110), fill=(40, 40, 40, 255))
        occluded_frame = compose_frame(cell, lit, occluding_bubble)
        with self.assertRaisesRegex(AssertionError, 'rim light in frame 0'):
            self._assert_frame_layers(
                occluded_frame, cell=cell, shape=shape, lit=lit, bubble=occluding_bubble,
                index=0, expect_particles=True, unsquashed_lit=unsquashed_lit,
            )

        with self.assertRaisesRegex(AssertionError, 'bubble in frame 0'):
            self._assert_frame_layers(
                Image.alpha_composite(cell, lit), cell=cell, shape=shape, lit=lit, bubble=bubble,
                index=0, expect_particles=True, unsquashed_lit=unsquashed_lit,
            )

        with self.assertRaisesRegex(AssertionError, 'particles in frame 0'):
            self._assert_frame_layers(
                Image.alpha_composite(lit, bubble), cell=cell, shape=shape, lit=lit, bubble=bubble,
                index=0, expect_particles=True, unsquashed_lit=unsquashed_lit,
            )

        with self.assertRaisesRegex(AssertionError, 'sprite in frame 0'):
            self._assert_frame_layers(
                Image.alpha_composite(cell, bubble), cell=cell, shape=shape, lit=lit, bubble=bubble,
                index=0, expect_particles=True, unsquashed_lit=unsquashed_lit,
            )

        with self.assertRaisesRegex(AssertionError, 'squash in frame 0'):
            self._assert_frame_layers(
                compose_frame(cell, unsquashed_lit, bubble), cell=cell, shape=shape, lit=lit,
                bubble=bubble, index=0, expect_particles=True, unsquashed_lit=unsquashed_lit,
            )

    def test_combined_effects_tolerates_elapsed_time(self):
        ticks = count(step=10)
        with patch('time.monotonic', side_effect=lambda: next(ticks)):
            self.test_combined_effects_saved_cells_and_seed()

    def test_combined_effects_saved_cells_and_seed(self):
        source, bubble = self._make_inputs()
        original = source.tobytes()
        bubble_original = bubble.tobytes()
        unsquashed_lit, _ = composite(source, rim=RIM)

        def render(seed, check_layers=False):
            particles, record = render_strip('dust_puff', seed=seed, cell=SIZE, frames=len(FACTORS))
            particle_original = particles.tobytes()
            self.assertEqual((record['cell_width'], record['cell_height'], record['frames']),
                             (*SIZE, len(FACTORS)))
            frames, shapes, particle_cells = [], [], []
            for index, factor in enumerate(FACTORS):
                shape = squash(source, factor, pivot_xy=(64, 102))
                shapes.append(shape.getchannel('A').getbbox())
                shape_original = shape.tobytes()
                lit, _ = composite(shape, rim=RIM)
                self.assertEqual(shape.tobytes(), shape_original)
                cell = particles.crop((index * SIZE[0], 0, (index + 1) * SIZE[0], SIZE[1]))
                particle_cells.append(cell)
                frame = compose_frame(cell, lit, bubble)
                if check_layers:
                    self._assert_frame_layers(
                        frame, cell=cell, shape=shape, lit=lit, bubble=bubble, index=index,
                        expect_particles=index < len(FACTORS) - 1,  # The particle strip ends clear by contract.
                        unsquashed_lit=unsquashed_lit if factor != 1.0 else None,
                    )
                    left, top, right, bottom = frame.getchannel('A').getbbox()
                    self.assertGreaterEqual(min(left, top, SIZE[0] - right, SIZE[1] - bottom), 2)
                frames.append(frame)
            self.assertEqual(len(set(shapes)), len(FACTORS))
            self.assertEqual(particles.tobytes(), particle_original)
            self.assertEqual(source.tobytes(), original)
            self.assertEqual(bubble.tobytes(), bubble_original)
            return frames, particle_cells

        frames, particles = render(7, check_layers=True)
        repeat, repeat_particles = render(7)
        changed, changed_particles = render(8)
        self.assertEqual([f.tobytes() for f in frames], [f.tobytes() for f in repeat])
        self.assertEqual([p.tobytes() for p in particles], [p.tobytes() for p in repeat_particles])
        self.assertTrue(any(different(a, b) for a, b in zip(particles, changed_particles)))
        self.assertTrue(any(different(a, b) for a, b in zip(frames, changed)))

        strip = Image.new('RGBA', (SIZE[0] * len(frames), SIZE[1]))
        sheet = Image.new('RGBA', (SIZE[0] * 2, SIZE[1] * 2))
        for index, frame in enumerate(frames):
            strip.paste(frame, (index * SIZE[0], 0))
            sheet.paste(frame, ((index % 2) * SIZE[0], (index // 2) * SIZE[1]))
        with tempfile.TemporaryDirectory() as directory:
            for name, image, columns in (('strip.png', strip, len(frames)), ('sheet.png', sheet, 2)):
                path = Path(directory) / name
                image.save(path)
                with Image.open(path) as saved:
                    self.assertEqual(saved.mode, 'RGBA')
                    self.assertEqual(saved.size, image.size)
                    for index, frame in enumerate(frames):
                        x, y = (index % columns) * SIZE[0], (index // columns) * SIZE[1]
                        self.assertEqual(saved.crop((x, y, x + SIZE[0], y + SIZE[1])).tobytes(),
                                         frame.tobytes(), (name, index))


if __name__ == '__main__':
    unittest.main()
