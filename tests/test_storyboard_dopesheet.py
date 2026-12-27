import sys
import json
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import storyboard_dopesheet as ds


class DopesheetTests(unittest.TestCase):
    def test_production_overlap_gap_cuts_and_escaping(self):
        scene = {'shots': [
            {'id': 'one', 'duration_frames': 20, 'instances': [
                {'id': '<Alice>', 'clips': [{'clip': 'walk@1', 'start_frame': 2, 'end_frame': 8, 'transition': {'kind': 'cut'}}]},
                {'id': 'Bob', 'clips': [{'clip': 'walk@1', 'start_frame': 5, 'end_frame': 10, 'transition': {'kind': 'cut'}}]}],
             'props': [{'id': 'box', 'ownership': [{'frame': 6, 'event': 'give'}]}]},
            {'id': 'two', 'duration_frames': 1, 'instances': [], 'props': []},
            {'id': 'three', 'duration_frames': 9, 'instances': [], 'props': []}]}
        clip = {'id': 'walk', 'version': '1', 'duration_frames': 6, 'mode': 'once',
                'tracks': {'root': {'offset': {'keys': [{'frame': 1}]}}},
                'contacts': [{'start_frame': 2, 'end_frame': 4, 'kind': 'foot'}], 'events': []}
        chart = ds.from_production([scene], [clip])
        root = ET.fromstring(ds.to_svg(chart))
        marks = root.findall('.//*[@data-kind]')
        def mark(kind, frame):
            return next(x for x in marks if x.get('data-kind') == kind and x.get('data-frame') == str(frame))
        self.assertEqual(mark('clip', 2).get('data-end'), '8')
        self.assertEqual(mark('clip', 5).get('data-end'), '10')
        self.assertEqual(mark('key', 3).get('data-frame'), '3')
        self.assertEqual(mark('contact', 4).get('data-end'), '6')
        self.assertEqual(mark('handoff', 6).get('data-frame'), '6')
        self.assertEqual(mark('cut', 20).get('data-frame'), '20')
        self.assertEqual(mark('cut', 21).get('data-frame'), '21')
        x2 = float(mark('clip', 2).get('x'))
        x5 = float(mark('clip', 5).get('x'))
        self.assertAlmostEqual(x5 - x2, 3 * ds.PLOT_WIDTH / 30, places=4)
        self.assertIn('&lt;Alice&gt;', ds.to_svg(chart))
        self.assertIn('&lt;Alice&gt;', ds.to_html(chart))
        self.assertNotIn('<Alice>', ds.to_html(chart))

    def test_exact_seconds_and_animation3d_subframes(self):
        rig = {'id': 'rig', 'duration': 1, 'fps': 24,
               'tracks': [{'target': 'joint', 'path': 'rotation', 'times': [0.5]}],
               'events': [{'time': 0.25, 'type': 'foot_contact'}], 'contacts': []}
        chart = ds.from_rig_clip(rig, fps={'numerator': 24000, 'denominator': 1001})
        self.assertEqual(chart.lanes[0].marks[1].start, Fraction(12000, 1001))
        root = ET.fromstring(ds.to_svg(chart))
        key = root.find('.//*[@data-kind="key"]')
        self.assertEqual(key.get('data-frame'), '12000/1001')
        clip = {'id': '3d', 'duration_frames': 10, 'tracks': [{'id': 'track', 'keys': [{'time': {'frame': 3, 'subframe_ticks': 500000}}]}], 'events': [{'type': 'handoff', 'frame': 4}], 'contacts': []}
        root = ET.fromstring(ds.to_svg(ds.from_animation3d_clip(clip)))
        self.assertEqual(root.find('.//*[@data-kind="key"]').get('data-frame'), '7/2')
        self.assertIsNotNone(root.find('.//*[@data-kind="handoff"]'))

    def test_sparse_timeline_is_bounded_and_sequence_uses_absolute_frames(self):
        seq = {'shots': [{'id': 'a', 'start_frame': 0, 'duration_frames': 5000000, 'clip_placements': []},
                         {'id': 'b', 'start_frame': 5000000, 'duration_frames': 5,
                          'clip_placements': [{'id': 'p', 'actor_id': 'b', 'start_frame': 5000001, 'duration_frames': 2, 'clip': {'id': 'x'}}]}], 'total_frames': 5000005}
        root = ET.fromstring(ds.to_svg(ds.from_animation3d_sequence(seq)))
        self.assertLessEqual(int(root.get('width')), 1600)
        self.assertEqual(root.find('.//*[@data-kind="clip"]').get('data-frame'), '5000001')
        self.assertLess(len(list(root.iter())), 100)

    def test_loop_clipping_and_budget(self):
        clip = {'id': 'walk', 'version': '1', 'duration_frames': 4, 'mode': 'loop',
                'tracks': {}, 'root': {'offset': {'keys': [{'frame': 1}]}},
                'contacts': [{'start_frame': 2, 'end_frame': 4, 'kind': 'foot'}], 'events': []}
        scene = {'shots': [{'id': 'shot', 'duration_frames': 11, 'instances': [
            {'id': 'actor', 'clips': [{'clip': 'walk@1', 'start_frame': 1, 'end_frame': 10}]}]}]}
        chart = ds.from_production([scene], [clip])
        self.assertEqual([m.start for m in chart.lanes[0].marks if m.kind == 'key'], [2, 6, 10])
        self.assertEqual([(m.start, m.end) for m in chart.lanes[0].marks if m.kind == 'contact'], [(3, 5), (7, 9)])
        scene['shots'][0]['instances'][0]['clips'][0]['end_frame'] = 10000000
        with self.assertRaises(ValueError):
            ds.from_production([scene], [clip])

    def test_cli_writes_parseable_offline_files(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            clip = {'id': 'walk', 'version': '1', 'duration_frames': 4, 'mode': 'once',
                    'tracks': {'root': {'offset': {'keys': [{'frame': 2}]}}}, 'contacts': [], 'events': []}
            (base / 'clip.json').write_text(json.dumps(clip), encoding='utf-8')
            subprocess.run([sys.executable, str(Path(ds.__file__)), str(base / 'clip.json'),
                            '--format', 'production-clip', '--svg', str(base / 'out.svg'),
                            '--html', str(base / 'out.html')], check=True)
            root = ET.parse(base / 'out.svg').getroot()
            self.assertEqual(root.find('.//*[@data-kind="key"]').get('data-frame'), '2')
            self.assertIn('data-lane', (base / 'out.html').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
