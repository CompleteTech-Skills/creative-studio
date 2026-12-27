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
    def test_sequence_uses_separate_layer_lane_without_actor(self):
        placement = {
            'id': 'p', 'clip': {'kind': 'clip', 'id': 'walk', 'version': '1.0.0',
                                'path': 'walk.json', 'sha256': '0' * 64},
            'start_frame': 2, 'duration_frames': 4, 'source_in_frame': 0,
            'playback_rate': {'numerator': 1, 'denominator': 1},
            'blend_in_frames': 0, 'blend_out_frames': 0, 'weight': 1,
            'layer_id': 'background', 'enabled': True,
        }
        shot = {'id': 'shot', 'scene_id': 'scene', 'active_camera_id': 'camera',
                'start_frame': 0, 'duration_frames': 8, 'clip_placements': [
                    placement, dict(placement, id='other', actor_id='background')]}
        sequence = {'schema_version': 1, 'kind': 'animation_sequence_3d',
                    'id': 'seq', 'version': '1.0.0', 'shots': [shot], 'markers': [],
                    'fps': {'numerator': 24, 'denominator': 1}, 'total_frames': 8}
        chart = ds.from_animation3d_sequence(sequence)
        self.assertEqual([lane.label for lane in chart.lanes], ['Layer: background', 'background / Layer: background'])
        mark, = chart.lanes[0].marks
        self.assertEqual((mark.label, mark.start, mark.end), ('walk', 2, 6))

    def test_instance_key_paints_above_clip_and_contact(self):
        instance = {'id': 'Milo', 'tracks': {'mouth': {'keys': [{'frame': 92}]}},
                    'clips': [{'clip': 'idle@1', 'start_frame': 84, 'end_frame': 144}]}
        scene = {'shots': [{'duration_frames': 144, 'instances': [instance]}]}
        clip = {'id': 'idle', 'version': '1', 'duration_frames': 60,
                'contacts': [{'start_frame': 4, 'end_frame': 12}]}
        chart = ds.from_production([scene], [clip])
        svg = ds.to_svg(chart)
        marks = ET.fromstring(svg).findall('.//{*}g/*[@data-kind]')
        self.assertEqual([(m.get('data-kind'), m.get('data-frame')) for m in marks],
                         [('clip', '84'), ('contact', '88'), ('key', '92')])
        self.assertIn(svg, ds.to_html(chart))

    def test_sequence_overlapping_placements_have_distinct_rows(self):
        walk = {'id': 'a', 'actor_id': 'Milo', 'layer_id': 'base', 'enabled': True,
                'start_frame': 0, 'duration_frames': 24, 'clip': {'id': 'walk'}}
        placements = [dict(walk, id='later', start_frame=24),
                      walk, dict(walk, id='b', layer_id='upper', clip={'id': 'wave'}),
                      dict(walk, id='c', clip={'id': 'blend'})]
        seq = {'total_frames': 48, 'shots': [{'start_frame': 0, 'clip_placements': placements}]}
        root = ET.fromstring(ds.to_svg(ds.from_animation3d_sequence(seq)))
        bars = root.findall('.//*[@data-kind="clip"][@data-frame="0"]')
        self.assertEqual(len({bar.get('y') for bar in bars}), 3)
        self.assertEqual(len(root.findall('{*}g')), 3)
        for group in root.findall('{*}g'):
            title = group.find('*[@data-frame="0"]/{*}title').text
            label = group.find('{*}text').text
            self.assertIn('Milo', label)
            self.assertIn('upper' if 'wave' in title else 'base', label)

    def test_sequence_inline_keys_use_shot_and_placement_origins(self):
        override = {'id': 'turn', 'keys': [{'time': {'frame': 3, 'subframe_ticks': 500000}}]}
        weight = {'id': 'fade', 'keys': [{'time': {'frame': 1, 'subframe_ticks': 125000}}]}
        placement = {'id': 'p', 'layer_id': 'base', 'clip': {'id': 'walk'},
                     'start_frame': 17, 'duration_frames': 7, 'weight_track': weight}
        seq = {'total_frames': 24, 'shots': [
            {'id': 'a', 'start_frame': 0, 'duration_frames': 8},
            {'id': 'b', 'start_frame': 8, 'duration_frames': 8,
             'actor_overrides': {'Milo': [override]}},
            {'id': 'c', 'start_frame': 16, 'duration_frames': 8,
             'clip_placements': [placement, dict(placement, id='off', enabled=False)]}]}
        root = ET.fromstring(ds.to_svg(ds.from_animation3d_sequence(seq)))
        keys = root.findall('.//*[@data-kind="key"]')
        self.assertEqual([k.get('data-frame') for k in keys], ['23/2', '145/8'])
        for key, track, x in zip(keys, ('turn', 'fade'), (575, 906.25)):
            self.assertIn(track, key.find('{*}title').text)
            self.assertEqual(float(key.get('points').split(',')[0]), ds.LEFT + x)

    def test_component_named_keys_and_sibling(self):
        def component(frame):
            return {'rotation': {'interpolation': 'linear', 'keys': [
                {'frame': 0, 'value': 0}, {'frame': frame, 'value': 1}]}}
        tracks = {'body': {'keys': component(2), 'arm': component(3)}}
        self.assertCountEqual(ds.keys(tracks), [0, 2, 0, 3])

    def test_marker_text_is_valid_xml(self):
        marker = {'id': 'cue', 'type': 'marker', 'frame': 1,
                  'name': 'A\x01\ud800\ufffe\uffff\t<&\U0001f3ac'}
        chart = ds.from_animation3d_sequence({'total_frames': 2, 'shots': [], 'markers': [marker]})
        root = ET.fromstring(ds.to_svg(chart))
        title = root.find('.//*[@data-kind="marker"]/{*}title')
        self.assertEqual(title.text, 'marker: A' + '\ufffd' * 4 + '\t<&\U0001f3ac (1)')
        self.assertIn('A' + '\ufffd' * 4, ds.to_html(chart))

    def test_cli_refuses_output_collisions_without_changing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            project = base / 'project.json'
            scene = base / 'scene.json'
            clip = base / 'clip.json'
            project.write_text(json.dumps({'scenes': [{'path': scene.name}],
                                           'clips': [{'path': clip.name}]}), encoding='utf-8')
            scene.write_text('{"shots": []}', encoding='utf-8')
            clip.write_text('{"id":"walk","version":"1"}', encoding='utf-8')
            link = base / 'alias'
            link.hardlink_to(clip)
            original = {p: p.read_bytes() for p in base.iterdir()}
            fresh = base / 'new'
            for svg, html in [(fresh, fresh), (project, fresh), (fresh, scene),
                              (clip, fresh), (fresh, link)]:
                with self.subTest(svg=svg.name, html=html.name):
                    result = subprocess.run([sys.executable, ds.__file__, project,
                                             '--format', 'production-project',
                                             '--svg', svg, '--html', html], capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual({p: p.read_bytes() for p in base.iterdir()}, original)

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
