"""Regression coverage for noncontiguous integer pixel views in PNG export."""
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from PIL import Image
import lookdev_textures as textures


class IntegerPixelViewTests(unittest.TestCase):
    def _pattern(self):
        # Different values in every location and channel, including colored
        # pixels whose independent alpha value is zero.
        return np.array([
            [[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 1]],
            [[0, 1, 1, 0], [1, 0, 0, 1], [0, 0, 1, 0], [1, 1, 1, 1], [0, 1, 0, 0]],
            [[1, 1, 0, 1], [0, 0, 1, 0], [1, 0, 1, 1], [0, 1, 1, 0], [1, 0, 0, 0]],
        ], dtype=np.int64)

    def _view_with_sentinels(self, dtype, layout):
        pattern = self._pattern().astype(dtype)
        backing = np.full((5, 7, 4), 37, dtype=dtype)
        writable = backing[1:4, 1:6, :]
        if layout == 'reversed':
            view = writable[:, ::-1, :]
        else:
            view = writable.transpose(1, 0, 2)
        view[...] = pattern if layout == 'reversed' else pattern.transpose(1, 0, 2)
        view.setflags(write=False)
        return backing, view

    def _decoded(self, encoded):
        with Image.open(io.BytesIO(encoded)) as image:
            return np.asarray(image).copy()

    def test_noncontiguous_readonly_signed_views_preserve_pixels_and_storage(self):
        for dtype in (np.int8, np.int64):
            for layout in ('reversed', 'transposed'):
                for encoding in ('data', 'srgb'):
                    with self.subTest(dtype=dtype, layout=layout, encoding=encoding):
                        backing, view = self._view_with_sentinels(dtype, layout)
                        before = backing.copy()
                        # Index the supplied view itself, so expected output
                        # follows its logical order rather than backing layout.
                        expected = np.empty(view.shape, dtype=np.uint8)
                        for y in range(view.shape[0]):
                            for x in range(view.shape[1]):
                                for channel in range(4):
                                    expected[y, x, channel] = 255 if int(view[y, x, channel]) == 1 else 0

                        actual = self._decoded(textures.encode_png(view, encoding=encoding))
                        np.testing.assert_array_equal(actual, expected)
                        np.testing.assert_array_equal(backing, before)

    def test_out_of_range_readonly_view_is_rejected_without_storage_writes(self):
        for dtype in (np.int8, np.int64):
            for layout in ('reversed', 'transposed'):
                with self.subTest(dtype=dtype, layout=layout):
                    backing, view = self._view_with_sentinels(dtype, layout)
                    writable_sample = backing[1:4, 1:6, :]
                    writable_sample[0, 0, 2] = 2
                    view.setflags(write=False)
                    before = backing.copy()
                    with self.assertRaises(textures.RigError):
                        textures.encode_png(view, encoding='data')
                    np.testing.assert_array_equal(backing, before)

    def test_pattern_has_known_answers_for_row_and_channel_displacement(self):
        expected = self._pattern().astype(np.uint8) * 255
        self.assertFalse(np.array_equal(expected, expected[::-1, :, :]))
        self.assertFalse(np.array_equal(expected, expected[:, :, [1, 0, 2, 3]]))


if __name__ == '__main__':
    unittest.main()
