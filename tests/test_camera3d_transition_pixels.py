"""CPU pixel execution for validated Camera3D transition documents."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from camera3d_transition_pixels import apply_transition, MAX_PIXELS
from rig_errors import RigError


def transition(kind='dissolve', *, duration=4, curve='linear', direction='left', color=(0, 0, 0, 1)):
    return {
        'schema_version': 1, 'kind': 'camera3d-transition', 'id': 'transition',
        'version': '1.0.0',
        'type': kind, 'duration_frames': duration,
        'overlap': 'none' if kind == 'cut' else 'tail-head',
        'color_rgba': list(color), 'direction': direction, 'curve': curve,
    }


def apply(a, b, doc, position, *, start=10, duration=4, **kwargs):
    return apply_transition(a, b, doc, position, start_frame=start,
                            duration_frames=duration, **kwargs)


class TransitionPixelsTests(unittest.TestCase):
    def test_dissolve_linear_fractional_progress_and_hdr(self):
        outgoing = np.array([[[2.0, 0.0, 0.0, 1.0], [0.0, 2.0, 0.0, 1.0]]])
        incoming = np.array([[[0.0, 0.0, 4.0, 1.0], [2.0, 2.0, 2.0, 1.0]]])
        before_a, before_b = outgoing.copy(), incoming.copy()
        result = apply(outgoing, incoming, transition(), F(11, 1))
        np.testing.assert_array_equal(result, [[[1.5, 0, 1, 1], [.5, 2, .5, 1]]])
        np.testing.assert_array_equal(outgoing, before_a)
        np.testing.assert_array_equal(incoming, before_b)
        self.assertFalse(np.shares_memory(result, outgoing))

    def test_smoothstep_curve_is_applied_to_progress(self):
        a = np.array([[[0., 0., 0., 1.]]])
        b = np.array([[[4.0, 2.0, 1.0, 1.0]]])
        result = apply(a, b, transition(curve='smoothstep'), F(11))
        # At t=1/4, smoothstep(t)=5/32.
        np.testing.assert_allclose(result, [[[5/8, 5/16, 5/32, 1]]], atol=0, rtol=0)

    def test_one_frame_overlap_has_explicit_half_open_endpoints(self):
        a = np.array([[[1., 0., 0., 1.]]])
        b = np.array([[[0., 0., 1., 1.]]])
        doc = transition(duration=1)
        np.testing.assert_array_equal(apply(a, b, doc, F(10), duration=1), a)
        np.testing.assert_array_equal(apply(a, b, doc, F(21, 2), duration=1), [[[.5, 0, .5, 1]]])
        with self.assertRaises(RigError):
            apply(a, b, doc, F(11), duration=1)

    def test_wipes_use_pixel_centers_and_each_direction(self):
        a = np.zeros((2, 4, 4), dtype=np.float64)
        b = np.empty_like(a)
        for y in range(2):
            for x in range(4):
                b[y, x] = [x + 1, 10 + y, 20 + x + y, 1]
        expected = {
            'left': [[1, 2, 0, 0], [1, 2, 0, 0]],
            'right': [[0, 0, 3, 4], [0, 0, 3, 4]],
            'up': [[1, 2, 3, 4], [0, 0, 0, 0]],
            'down': [[0, 0, 0, 0], [1, 2, 3, 4]],
        }
        for direction, mask in expected.items():
            with self.subTest(direction=direction):
                result = apply(a, b, transition('wipe', direction=direction), F(12))
                for y in range(2):
                    for x in range(4):
                        np.testing.assert_array_equal(result[y, x], b[y, x] if mask[y][x] else a[y, x])

    def test_fade_through_color_midpoint_and_transparent_alpha(self):
        a = np.array([[[2., 0., 0., 1.]]])
        b = np.array([[[0., 0., 4., 1.]]])
        doc = transition('fade', duration=4, color=(0.2, 0.4, 0.8, 1))
        np.testing.assert_array_equal(apply(a, b, doc, F(12)), [[[.2, .4, .8, 1]]])
        eased = transition('fade', duration=4, curve='smoothstep', color=(0.2, 0.4, 0.8, 1))
        np.testing.assert_array_equal(apply(a, b, eased, F(11)), [[[1.1, .2, .4, 1]]])
        transparent = np.array([[[99., 88., 77., 0.]]])
        half = apply(transparent, b, transition(), F(12))
        np.testing.assert_array_equal(half, [[[0., 0., 4., .5]]])
        empty = apply(transparent, transparent * np.array([1., 2., 3., 1.]), transition(), F(12))
        np.testing.assert_array_equal(empty, [[[0., 0., 0., 0.]]])

    def test_premultiplied_input_and_output_associations(self):
        # Straight red and premultiplied blue each carry half coverage.
        outgoing = np.array([[[.5, 0., 0., .5]]])
        incoming = np.array([[[0., 0., .5, .5]]])
        result = apply(outgoing, incoming, transition(), F(12),
                       alpha='premultiplied', output_alpha='straight')
        np.testing.assert_array_equal(result, [[[.5, 0., .5, .5]]])
        premultiplied = apply(outgoing, incoming, transition(), F(12),
                              alpha='premultiplied', output_alpha='premultiplied')
        np.testing.assert_array_equal(premultiplied, [[[.25, 0., .25, .5]]])
        hidden = np.array([[[9., 8., 7., 0.]]])
        transparent = apply(hidden, hidden, transition(), F(12),
                            alpha='premultiplied', output_alpha='premultiplied')
        np.testing.assert_array_equal(transparent, [[[0., 0., 0., 0.]]])

    def test_invalid_samples_sizes_encodings_and_budget(self):
        a = np.zeros((1, 2, 4), dtype=np.float64)
        b = np.ones_like(a)
        doc = transition()
        for position in (True, 10.5, F(9), F(14)):
            with self.subTest(position=position), self.assertRaises(RigError):
                apply(a, b, doc, position)
        with self.assertRaises(RigError): apply(a, b[:, :1], doc, F(11))
        with self.assertRaises(RigError): apply(a.astype(np.int32), b, doc, F(11))
        invalid = a.copy(); invalid[0, 0, 0] = np.nan
        with self.assertRaises(RigError): apply(invalid, b, doc, F(11))
        invalid_alpha = b.copy(); invalid_alpha[0, 0, 3] = 1.1
        with self.assertRaises(RigError): apply(a, invalid_alpha, doc, F(11))
        with self.assertRaises(RigError): apply(a, b, doc, F(11), input_encoding='srgb')
        with self.assertRaises(RigError): apply(a, b, doc, F(11), output_encoding='rec709')
        too_many = np.broadcast_to(np.zeros((1, 4)), (MAX_PIXELS + 1, 4))
        with self.assertRaises(RigError): apply(too_many, too_many, doc, F(11))
        malformed = deepcopy(doc)
        malformed['direction'] = 'diagonal'
        with self.assertRaises(ValueError): apply(a, b, malformed, F(11))

    def test_cut_switches_at_boundary_without_overlap(self):
        a = np.array([[[1., 0., 0., 1.]]])
        b = np.array([[[0., 1., 0., 1.]]])
        doc = transition('cut', duration=0)
        np.testing.assert_array_equal(apply(a, b, doc, F(9), duration=0), a)
        np.testing.assert_array_equal(apply(a, b, doc, F(10), duration=0), b)


if __name__ == '__main__':
    unittest.main()
