"""Saved character-pack coverage for transparent RGB measurements."""
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from profile_spec import load_profile
from studio_qa_runner import measure_atlas


class CharacterPackResidueAcceptance(unittest.TestCase):
    def test_saved_pack_active_and_unused_residue(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack = {}
            for name, color, counts in (
                ('amber', (220, 60, 30, 255), (3, 1)),
                ('blue', (20, 80, 210, 255), (2, 3)),
            ):
                profile = load_profile({
                    'schema_version': 1, 'id': name,
                    'layout': {'columns': 3, 'cell_width': 8, 'cell_height': 8},
                    'states': [
                        {'id': state, 'frames': count, 'durations': [100] * count,
                         'purpose': state}
                        for state, count in zip(('idle', 'wave'), counts)
                    ],
                })
                atlas = Image.new('RGBA', (24, 16))
                draw = ImageDraw.Draw(atlas)
                for row, count in enumerate(counts):
                    for column in range(count):
                        draw.rectangle((column * 8 + 3, row * 8 + 3,
                                        column * 8 + 4, row * 8 + 4), fill=color)
                path = root / (name + '.png')
                atlas.save(path)
                pack[name] = (path, profile)

            def reopen(path):
                with Image.open(path) as image:
                    self.assertEqual(image.format, 'PNG')
                    return image.convert('RGBA')

            def measure(order):
                return {name: measure_atlas(reopen(pack[name][0]), pack[name][1])
                        for name in order}

            def residues(results):
                return [
                    (name, state['state'], kind, cell['row'], cell['column'],
                     cell['transparent_rgb_residue_pixels'], cell['transparent_rgb_residue_bounds'])
                    for name, result in results.items()
                    for state in result['states']
                    for kind in ('frames', 'unused_cells')
                    for cell in state[kind]
                    if cell['transparent_rgb_residue_pixels']
                ]

            order = ('amber', 'blue')
            clean = measure(order)
            self.assertEqual(residues(clean), [])
            self.assertEqual([clean[n]['profile_id'] for n in order], list(order))
            path = pack['blue'][0]
            original = reopen(path)
            modified = original.copy()
            # Blue, wave, active column 2, local pixel (1, 2).
            point = (17, 10)
            self.assertEqual(modified.getpixel(point), (0, 0, 0, 0))
            modified.putpixel(point, (7, 19, 31, 0))
            modified.save(path)
            changed = reopen(path)
            self.assertEqual(changed.getpixel(point), (7, 19, 31, 0))
            for background in ((255, 255, 255, 255), (0, 0, 0, 255)):
                base = Image.new('RGBA', original.size, background)
                self.assertEqual(Image.alpha_composite(base, original).tobytes(),
                                 Image.alpha_composite(base, changed).tobytes())
            expected = [('blue', 'wave', 'frames', 1, 2, 1, [1, 2, 2, 3])]
            self.assertEqual(residues(measure(order)), expected)
            self.assertEqual(residues(measure(tuple(reversed(order)))), expected)

            # Restore before checking a different character's unused cell.
            original.save(path)
            unused_path = pack['amber'][0]
            unused_original = reopen(unused_path)
            unused = unused_original.copy()
            unused_point = (10, 13)  # wave, unused column 1, local (2, 5)
            self.assertEqual(unused.getpixel(unused_point), (0, 0, 0, 0))
            unused.putpixel(unused_point, (0, 42, 0, 0))
            unused.save(unused_path)
            self.assertEqual(reopen(unused_path).getpixel(unused_point), (0, 42, 0, 0))
            expected_unused = [('amber', 'wave', 'unused_cells', 1, 1, 1, [2, 5, 3, 6])]
            self.assertEqual(residues(measure(order)), expected_unused)
            self.assertEqual(residues(measure(tuple(reversed(order)))), expected_unused)
            unused_original.save(unused_path)
            self.assertEqual(residues(measure(order)), [])
            self.assertEqual(residues(measure(tuple(reversed(order)))), [])


if __name__ == '__main__':
    unittest.main()
