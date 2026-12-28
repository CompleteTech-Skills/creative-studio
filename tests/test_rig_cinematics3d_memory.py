import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from cinematics3d_memory import estimate_memory
from test_rig_cinematics3d_contracts import doc, external, COLOR, RATE, START, END


def render(width=10, height=5):
    return doc('render', 'render', scene=external('cinematics3d-scene'),
               source_snapshot=external('render3d-snapshot', 'snapshot'), graph=None,
               color=COLOR, width=width, height=height, fps=RATE, start=START, end=END,
               max_pixels=width * height, output='exr', audio_streams=0,
               policy=dict(allow_approximation=False, on_unavailable='reject'))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.passes = [dict(type='rgba', bytes_per_component=2, count=1),
                       dict(type='depth', bytes_per_component=4, count=1),
                       dict(type='vector', bytes_per_component=4, count=1),
                       dict(type='matte', bytes_per_component=1, count=2)]

    def test_exact_budget_and_one_under(self):
        result = estimate_memory(render(), self.passes, concurrent_frames=3, budget_bytes=3300)
        self.assertTrue(result['within_budget'])
        self.assertEqual([p['bytes_per_frame'] for p in result['passes']], [400, 200, 400, 100])
        self.assertEqual(result['bytes_per_frame'], 1100)
        self.assertEqual(result['simultaneous_bytes'], 3300)
        self.assertEqual([p['type'] for p in result['limiting_contributions']], ['rgba', 'vector', 'depth', 'matte'])
        self.assertFalse(estimate_memory(render(), self.passes, concurrent_frames=3, budget_bytes=3299)['within_budget'])
        self.assertTrue(result['unknown_overheads'])

    def test_maximum_dimensions_and_other_types(self):
        result = estimate_memory(render(16384, 16384), [dict(type='normal', bytes_per_component=8, count=2),
            dict(type='scalar', bytes_per_component=1, count=1)], concurrent_frames=2, budget_bytes=0)
        self.assertEqual(result['bytes_per_frame'], 16384**2 * 49)
        self.assertEqual(result['simultaneous_bytes'], 16384**2 * 98)

    def test_integral_float_dimensions_keep_one_byte_overrun(self):
        count = 9007199254740993
        for width, height in [(1.0, 1), (1, 1.0), (1.0, 1.0)]:
            with self.subTest(width=width, height=height):
                result = estimate_memory(render(width, height),
                    [dict(type='scalar', bytes_per_component=1, count=count)],
                    concurrent_frames=1, budget_bytes=count - 1)
                self.assertEqual(result['passes'][0]['bytes_per_frame'], count)
                self.assertIs(type(result['simultaneous_bytes']), int)
                self.assertEqual(result['simultaneous_bytes'], count)
                self.assertFalse(result['within_budget'])

    def test_variable_layout_requires_explicit_channels(self):
        entry = dict(type='cryptomatte', bytes_per_component=4, count=2)
        with self.assertRaises(RigError): estimate_memory(render(), [entry], concurrent_frames=1, budget_bytes=10000)
        entry['channels'] = 8
        result = estimate_memory(render(), [entry], concurrent_frames=1, budget_bytes=10000)
        self.assertEqual(result['bytes_per_frame'], 3200)

    def test_invalid_inputs(self):
        for key, value in [('type', 'unknown'), ('type', []), ('count', 0), ('count', -1), ('count', True),
                           ('count', 1.5), ('bytes_per_component', 0), ('bytes_per_component', True),
                           ('channels', 5), ('extra', 1)]:
            entry = deepcopy(self.passes[0]); entry[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(RigError):
                estimate_memory(render(), [entry], concurrent_frames=1, budget_bytes=10000)
        for frames, budget in [(0, 0), (-1, 0), (True, 0), (1.5, 0), (1, -1), (1, True), (1, 1.5)]:
            with self.subTest(frames=frames, budget=budget), self.assertRaises(RigError):
                estimate_memory(render(), self.passes, concurrent_frames=frames, budget_bytes=budget)
        for passes in ([], None, {}, [self.passes[0], self.passes[0]]):
            with self.subTest(passes=passes), self.assertRaises(RigError):
                estimate_memory(render(), passes, concurrent_frames=1, budget_bytes=0)
        bad = render(); bad['max_pixels'] = 1
        with self.assertRaises(RigError): estimate_memory(bad, self.passes, concurrent_frames=1, budget_bytes=0)
        bad = render(); bad['kind'] = 'cinematics3d-shot'
        with self.assertRaises(RigError): estimate_memory(bad, self.passes, concurrent_frames=1, budget_bytes=0)


if __name__ == '__main__': unittest.main()
