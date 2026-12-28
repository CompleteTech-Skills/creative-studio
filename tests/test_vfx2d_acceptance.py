"""Exercise the existing 2D effects together on a synthetic sprite."""
from pathlib import Path
import sys
import tempfile
import time
import unittest

from PIL import Image, ImageChops, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vfx2d_bubbles import render_bubble
from vfx2d_compositor import composite
from vfx2d_particles import render_strip
from vfx2d_squash import squash


SIZE = (128, 128)
FACTORS = (.75, 1.0, 1.25, .9)


def different(first, second):
    # RGBA difference's alpha can be zero even when visible RGB changes.
    return ImageChops.difference(first.convert('RGB'), second.convert('RGB')).getbbox() is not None


class VfxAcceptanceTests(unittest.TestCase):
    def test_combined_effects_saved_cells_and_seed(self):
        start = time.monotonic()
        source = Image.new('RGBA', SIZE)
        ImageDraw.Draw(source).ellipse((50, 65, 77, 101), fill=(30, 100, 180, 255))
        original = source.tobytes()
        _, bubble, _ = render_bubble('Hi!', frame=SIZE, bubble_rect=(12, 8, 78, 42),
                                     speaker_xy=(87, 63), outline=2)
        bubble_original = bubble.tobytes()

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
                lit, _ = composite(shape, rim={'azimuth_deg': 90, 'thickness_px': 3,
                                               'color': '#ffffff', 'strength': 1})
                self.assertEqual(shape.tobytes(), shape_original)
                cell = particles.crop((index * SIZE[0], 0, (index + 1) * SIZE[0], SIZE[1]))
                particle_cells.append(cell)
                base = Image.alpha_composite(cell, lit)
                frame = Image.alpha_composite(base, bubble)
                if check_layers:
                    self.assertTrue(different(lit, shape), f'rim light in frame {index}')
                    self.assertTrue(different(frame, base), f'bubble in frame {index}')
                    if index < len(FACTORS) - 1:  # The particle strip ends clear by contract.
                        without_particles = Image.alpha_composite(lit, bubble)
                        self.assertTrue(different(frame, without_particles), f'particles in frame {index}')
                    self.assertTrue(different(frame, Image.alpha_composite(cell, bubble)),
                                    f'sprite in frame {index}')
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
        self.assertLess(time.monotonic() - start, 3.0)


if __name__ == '__main__':
    unittest.main()
