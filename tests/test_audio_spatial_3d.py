"""Offline checks for listener-relative stereo rendering."""
import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

@unittest.skipUnless(importlib.util.find_spec('numpy'), 'numpy is optional')
class SpatialAudioTests(unittest.TestCase):
    def test_pass_and_center(self):
        import numpy as np
        from audio_spatial_3d import render_stereo
        rate = 8000
        n = rate * 3
        t = np.arange(n) / rate
        positions = np.column_stack((np.linspace(-4, 4, n), np.zeros(n), np.ones(n)))
        stereo = render_stereo(np.sin(2*np.pi*440*t), rate, positions)
        def ratio(segment):
            energy = np.mean(stereo[segment]**2, axis=0)
            return 10*np.log10(energy[0]/energy[1])
        self.assertGreater(ratio(slice(2000, 6000)), 6)
        self.assertLess(ratio(slice(-6000, -2000)), -6)
        self.assertLess(abs(ratio(slice(rate+3600, rate+4400))), 0.5)

    def test_approach_doppler(self):
        import numpy as np
        from audio_spatial_3d import render_stereo
        rate = 8000
        n = rate * 3
        t = np.arange(n)/rate
        speed = 30.0
        pos = np.column_stack((np.zeros(n), np.zeros(n), 100-speed*t))
        out = render_stereo(np.sin(2*np.pi*500*t), rate, pos)[:, 0]
        segment = out[rate:2*rate]
        # Frequency from interpolated zero crossings avoids FFT-bin rounding.
        crossings = np.flatnonzero((segment[:-1] <= 0) & (segment[1:] > 0))
        self.assertGreater(len(crossings), 2)
        frequency = rate * (len(crossings)-1) / (crossings[-1]-crossings[0])
        self.assertLess(abs(frequency / 500 / (343/(343-speed)) - 1), .01)

    def test_validation_and_edges(self):
        import numpy as np
        from audio_spatial_3d import render_stereo
        samples = np.ones(100)
        positions = np.tile([0., 0., 1.], (100, 1))
        for rate in (0, -1, float('nan'), float('inf'), True):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                render_stereo(samples, rate, positions)
        for bad in (positions[:-1], np.full((100, 3), np.nan), np.zeros((100, 2)),
                    np.column_stack((np.arange(100)*100, np.zeros((100, 2))))):
            with self.assertRaises(ValueError):
                render_stereo(samples, 8000, bad)
        with self.assertRaises(ValueError):
            render_stereo([float('nan')]*100, 8000, positions)
        out = render_stereo(samples, 8000, positions)
        self.assertTrue(np.all(out[:20] == 0))
        at_origin = render_stereo(samples, 8000, np.zeros((100, 3)))
        self.assertTrue(np.isfinite(at_origin).all())
        self.assertTrue(np.allclose(at_origin[:, 0], at_origin[:, 1]))
