"""Scale-only positioned glyph animation exported to GLB."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_gltf import read_gltf
from typography_motion import Reveal, sample_glyph
from typography_reveal_glb import export_reveal_glb


def solid(pivot, half=0.5):
    """A small tetrahedral solid centered on a distinct authored pivot."""
    pivot = np.asarray(pivot, dtype=float)
    local = np.array([[0, 0, 0], [2 * half, 0, 0], [0, 2 * half, 0],
                      [0, 0, 2 * half]], dtype=float)
    return {'positions': local + pivot,
            'indices': np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]),
            'pivot': pivot}


class TypographyRevealGlbTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'title.glb'
        self.glyphs = [solid((2, 3, 1)), solid((7, 3, 1)), solid((12, 3, 1))]
        self.reveal = Reveal(stagger=4, duration=8, overshoot=0.25)

    def export_and_read(self, glyphs=None, reveal=None, *, fps=2):
        export_reveal_glb(self.glyphs if glyphs is None else glyphs,
                          self.path, self.reveal if reveal is None else reveal, fps=fps)
        return read_gltf(self.path)

    def test_staggered_peaks_intermediate_scales_and_settled_dimensions(self):
        doc = self.export_and_read()
        self.assertEqual(len(doc.json['animations']), 1)
        animation = doc.json['animations'][0]
        self.assertEqual(len(animation['channels']), len(self.glyphs))
        channel_by_node = {channel['target']['node']: channel for channel in animation['channels']}
        self.assertEqual(len(channel_by_node), len(self.glyphs))
        for index, glyph in enumerate(self.glyphs):
            channel = channel_by_node[index]
            self.assertEqual(channel['target']['path'], 'scale')
            sampler = animation['samplers'][channel['sampler']]
            times = doc.accessor(sampler['input']).reshape(-1)
            scales = doc.accessor(sampler['output']).reshape(-1, 3)
            self.assertTrue(np.all(np.diff(times) > 0))
            self.assertTrue(np.allclose(scales[:, 0], scales[:, 1]))
            self.assertTrue(np.allclose(scales[:, 1], scales[:, 2]))
            for frame in (index * 4, index * 4 + 2, index * 4 + 4,
                          index * 4 + 6, index * 4 + 8):
                at = np.flatnonzero(np.isclose(times, frame / 2))
                self.assertEqual(len(at), 1, (index, frame, times))
                expected, _opacity = sample_glyph(frame, index, self.reveal)
                self.assertAlmostEqual(float(scales[at[0], 0]), expected, places=6)
            peak_frame = index * 4 + 4
            peak_idx = int(np.argmin(np.abs(times - peak_frame / 2)))
            self.assertAlmostEqual(float(scales[peak_idx, 0]), 1.25, places=6)

            node = doc.json['nodes'][index]
            np.testing.assert_allclose(node['translation'], glyph['pivot'])
            mesh = doc.json['meshes'][node['mesh']]
            position_accessor = mesh['primitives'][0]['attributes']['POSITION']
            vertices = doc.accessor(position_accessor)
            np.testing.assert_allclose(vertices.min(axis=0), [0, 0, 0], atol=1e-6)
            np.testing.assert_allclose(vertices.max(axis=0), [1, 1, 1], atol=1e-6)
            # At settled scale the local dimensions match the authored solid.
            settled = scales[-1]
            np.testing.assert_allclose((vertices.max(axis=0) - vertices.min(axis=0)) * settled,
                                       [1, 1, 1], atol=1e-6)

    def test_repeated_glyphs_keep_distinct_nodes_and_pivots(self):
        repeated = [self.glyphs[0], self.glyphs[0], self.glyphs[0]]
        doc = self.export_and_read(repeated)
        nodes = [channel['target']['node'] for channel in doc.json['animations'][0]['channels']]
        self.assertEqual(len(nodes), len(set(nodes)))
        self.assertEqual(len(doc.json['meshes']), len(repeated))
        for i, glyph in enumerate(repeated):
            np.testing.assert_allclose(doc.json['nodes'][i]['translation'], glyph['pivot'])

    def test_invalid_timing_and_excessive_samples_are_rejected(self):
        for fps in (0, -1, 1e100, True, float('inf')):
            with self.subTest(fps=fps), self.assertRaises((ValueError, TypeError)):
                export_reveal_glb(self.glyphs, self.path, self.reveal, fps=fps)
        with self.assertRaises((ValueError, TypeError)):
            export_reveal_glb(self.glyphs, self.path, Reveal(duration=0), fps=2)
        with self.assertRaises((ValueError, TypeError)):
            export_reveal_glb(self.glyphs, self.path,
                              Reveal(stagger=1000000, duration=1000000), fps=30)


if __name__ == '__main__':
    unittest.main()
