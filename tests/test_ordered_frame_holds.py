"""Repeated frame content keeps its authored order and exposure in staging."""

from fractions import Fraction
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video as video


class OrderedFrameHolds(unittest.TestCase):
    def test_exposure_check_rejects_a_rounded_request_rate(self):
        make_request = video.make_request

        def rounded_request(source):
            request = make_request(source)
            request['source']['fps'] = {'numerator': 30, 'denominator': 1}
            return request

        with patch.object(video, 'make_request', side_effect=rounded_request):
            with self.assertRaisesRegex(AssertionError, '1, 5.*1001, 5000'):
                self.test_repeated_content_keeps_each_ordered_frame_and_its_exposure()

    def test_repeated_content_keeps_each_ordered_frame_and_its_exposure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            colors = {
                'zulu.png': (230, 20, 40),
                'amber.png': (15, 210, 60),
                'hold-first.png': (15, 210, 60),
                'hold-second.png': (15, 210, 60),
                'violet.png': (30, 50, 220),
                'return.png': (230, 20, 40),
            }
            for name, color in colors.items():
                with Image.new('RGB', (4, 2), color) as image:
                    image.save(root / name, format='PNG', compress_level=0)

            # These files intentionally repeat the exact encoded bytes under
            # separate paths, including a later return to the opening color.
            (root / 'hold-first.png').write_bytes((root / 'amber.png').read_bytes())
            (root / 'hold-second.png').write_bytes((root / 'amber.png').read_bytes())
            (root / 'return.png').write_bytes((root / 'zulu.png').read_bytes())
            ordered_names = [
                'zulu.png', 'amber.png', 'hold-first.png', 'hold-second.png',
                'violet.png', 'return.png',
            ]
            authored_colors = [
                (230, 20, 40), (15, 210, 60), (15, 210, 60),
                (15, 210, 60), (30, 50, 220), (230, 20, 40),
            ]
            fps = {'numerator': 30000, 'denominator': 1001}

            source = video.build_source(root, ordered_names, fps)
            self.assertEqual([frame['path'] for frame in source['frames']], ordered_names)
            self.assertEqual([frame['index'] for frame in source['frames']], list(range(6)))
            self.assertEqual(source['frames'][1]['sha256'], source['frames'][2]['sha256'])
            self.assertEqual(source['frames'][2]['sha256'], source['frames'][3]['sha256'])
            self.assertEqual(source['frames'][0]['sha256'], source['frames'][5]['sha256'])
            request = video.make_request(source)

            staged = root / 'staged'
            staged.mkdir()
            inventory = video._snapshot(request, root, staged)
            expected_names = ['%06d.png' % index for index in range(len(authored_colors))]
            self.assertEqual([item['path'] for item in inventory], expected_names)
            self.assertEqual(sorted(path.name for path in staged.iterdir()), expected_names)
            decoded_colors = []
            for name in expected_names:
                with Image.open(staged / name) as image:
                    decoded_colors.append(image.convert('RGB').getpixel((0, 0)))
            self.assertEqual(decoded_colors, authored_colors)

            rate = video.fps_fraction(request['source']['fps'])
            self.assertEqual(Fraction(len(inventory), 1) / rate, Fraction(1001, 5000))

            # Repeating a path aliases one source file and remains invalid;
            # repeated bytes at distinct paths above are valid frame holds.
            with self.assertRaisesRegex(ValueError, 'duplicate/aliased frame path'):
                video.build_source(root, ['zulu.png', 'zulu.png'], fps)


if __name__ == '__main__':
    unittest.main()
