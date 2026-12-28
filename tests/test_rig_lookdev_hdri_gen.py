"""Independent RGBE reader and checks for the procedural studio environment."""
import io
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import lookdev_hdri_gen as gen


def decode(data):
    stream = io.BytesIO(data)
    assert stream.readline() == b'#?RADIANCE\n'
    assert stream.readline() == b'FORMAT=32-bit_rle_rgbe\n'
    assert stream.readline() == b'\n'
    line = stream.readline().decode().split()
    assert line[0] == '-Y' and line[2] == '+X'
    height, width = int(line[1]), int(line[3])
    rows = []
    for _ in range(height):
        if 8 <= width <= 32767:
            assert stream.read(4) == bytes((2, 2, width >> 8, width & 255))
            channels = []
            for _ in range(4):
                channel = bytearray()
                while len(channel) < width:
                    code = stream.read(1)[0]
                    assert code != 0
                    if code > 128:
                        channel.extend(stream.read(1) * (code - 128))
                    else:
                        channel.extend(stream.read(code))
                assert len(channel) == width
                channels.append(channel)
            rgbe = zip(*channels)
        else:
            row = stream.read(4 * width)
            assert len(row) == 4 * width
            rgbe = (row[i:i+4] for i in range(0, len(row), 4))
        rows.append([tuple(math.ldexp(c, e - 136) for c in (r, g, b)) if e else (0., 0., 0.)
                     for r, g, b, e in rgbe])
    assert stream.read() == b''
    return rows


class StudioHDRTests(unittest.TestCase):
    def test_placement_dynamic_range_orientation_and_seam(self):
        width, height = 360, 180
        image = gen.studio_softbox_3point(width, height)
        decoded = decode(gen.encode_rgbe(image))
        def sample(lon, lat):
            x = int((lon + 180) / 360 * width) % width
            y = int((90 - lat) / 180 * height)
            return decoded[y][x]
        key, fill, rim = sample(-45, 30), sample(55, 15), sample(150, 35)
        self.assertGreater(key[0], 10)
        self.assertGreater(key[0], key[2])
        self.assertGreater(fill[2], fill[0])
        self.assertGreater(fill[2], 1)
        self.assertGreater(rim[0], 1)
        self.assertGreater(sum(rim), sum(sample(130, 35)) * 10)
        self.assertLess(max(sample(-45, -30)), .05)
        self.assertLess(max(sample(0, 70)), .05)
        for row in decoded:
            self.assertLess(max(abs(a-b) for a,b in zip(row[0], row[-1])), .02)
        self.assertEqual(len(image), height)
        for y in range(height):
            self.assertEqual(len(image[y]), width)
            for original, result in zip(image[y], decoded[y]):
                step = max(original) / 128
                for a, b in zip(original, result):
                    self.assertGreaterEqual(a, 0)
                    self.assertLessEqual(abs(a-b), step + 1e-12)
        self.assertEqual(gen.encode_rgbe(image), gen.encode_rgbe(gen.studio_softbox_3point(width, height)))

    def test_flat_and_rle_framing_and_near_black(self):
        for width in (1, 7, 8, 127, 128, 129, 257):
            row = [(0., 0., 0.), (1e-40, 1e-40, 1e-40), (2., .5, .125)]
            image = [[row[x % len(row)] for x in range(width)] for _ in range(2)]
            result = decode(gen.encode_rgbe(image))
            self.assertEqual(result[0][0], (0., 0., 0.))
            if width > 1:
                self.assertEqual(result[0][1], (0., 0., 0.))
            if width > 2:
                self.assertEqual(result[0][2], (2., .5, .125))

    def test_bad_dimensions_are_rejected(self):
        for width, height in [(0, 10), (-1, 4), (1, 0), (True, 2), (2.0, 4),
                              (gen.MAX_PIXELS + 1, 1), (2048, 2049), (32768, 1)]:
            with self.subTest(width=width, height=height), self.assertRaises(ValueError):
                gen.studio_softbox_3point(width, height)

    def test_bad_pixels_rejected(self):
        for image in ([], [[]], [[(1, 2, 3)], []], [[(-1, 0, 0)]],
                      [[(float('nan'), 0, 0)]], [[(float('inf'), 0, 0)]],
                      [[(1e100, 0, 0)]], [[(1, 2)]]):
            with self.subTest(image=image), self.assertRaises(ValueError):
                gen.encode_rgbe(image)


if __name__ == '__main__':
    unittest.main()
