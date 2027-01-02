import hashlib
import os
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
    def test_project_references_require_portable_paths_and_matching_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            folder = base / 'nested'
            folder.mkdir()
            scene = folder / 'scene.json'
            payload = b'{"time": 0.02}'
            scene.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            record = {'path': 'nested/scene.json', 'sha256': digest}
            self.assertEqual(ds.read_ref(base, record), {'time': Fraction(1, 50)})
            with self.assertRaisesRegex(ValueError, 'hash'):
                ds.read_ref(base, dict(record, sha256='0' * 64))
            for name in (str(scene), './nested/scene.json', 'nested//scene.json',
                         'nested/../nested/scene.json', r'nested\scene.json', 'a:b', 'a' * 1025):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    ds.read_ref(base, dict(record, path=name))

    def test_project_rejects_internal_file_and_directory_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            folder = base / 'nested'
            folder.mkdir()
            scene = folder / 'scene.json'
            scene.write_bytes(b'{}')
            try:
                (base / 'alias.json').symlink_to(scene)
                (base / 'alias').symlink_to(folder, target_is_directory=True)
            except OSError as error:
                if os.name == 'nt' and error.winerror == 1314:
                    self.skipTest('Creating symlinks requires Windows privileges')
                raise
            for name in ('alias.json', 'alias/scene.json'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    ds.read_ref(base, {'path': name, 'sha256': hashlib.sha256(b'{}').hexdigest()})

    def test_production_manifest_size_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            scene = base / 'scene.json'
            scene.write_bytes(b'{"shots":[]}'.ljust(16 * 1024 * 1024))
            self.assertEqual(ds.read_ref(base, {'path': scene.name}), {'shots': []})
            with scene.open('ab') as stream:
                stream.write(b' ')
            with self.assertRaisesRegex(ValueError, '16 MiB'):
                ds.read_ref(base, {'path': scene.name})
            result = subprocess.run([sys.executable, ds.__file__, scene, '--format', 'production-scene',
                                     '--svg', base / 'out.svg', '--html', base / 'out.html'],
                                    capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b'16 MiB', result.stderr)

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'Requires named pipes')
    def test_project_rejects_fifo_without_waiting_for_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            os.mkfifo(base / 'pipe')
            project = base / 'project.json'
            project.write_text('{"scenes":[{"path":"pipe"}],"clips":[]}', encoding='utf-8')
            result = subprocess.run([sys.executable, ds.__file__, project, '--format', 'production-project',
                                     '--svg', base / 'out.svg', '--html', base / 'out.html'],
                                    timeout=5, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b'regular file', result.stderr)

    def test_long_lane_labels_fit_before_marks_and_keep_suffixes(self):
        names = ['W' * 60 + suffix for suffix in 'AB']
        chart = ds.from_animation3d_clip({'duration_frames': 24,
                                          'tracks': [{'id': name} for name in names]})
        svg = ds.to_svg(chart)
        self.assertIn(svg, ds.to_html(chart))
        groups = ET.fromstring(svg).findall('{*}g')
        self.assertEqual(len(groups), 2)
        for group, name in zip(groups, names):
            label = group.find('{*}text')
            self.assertTrue(label.text.endswith(name[-1]))
            self.assertEqual(label.findtext('{*}title'), name)
            self.assertEqual(label.get('lengthAdjust'), 'spacingAndGlyphs')
            width = float(label.get('textLength'))
            self.assertGreaterEqual(width, 6 * len(label.text))
            self.assertLess(float(label.get('x')) + width,
                            float(group.find('{*}rect').get('x')) - ds.DIAMOND_RADIUS)

    def test_tick_bounds_and_exact_hover_values(self):
        sparse = ds.from_animation3d_sequence({'shots': [], 'total_frames': 5000005})
        rig = ds.from_rig_clip({'duration': 0.3333333333333333, 'fps': 24})
        for chart in (sparse, rig):
            with self.subTest(end=chart.end):
                svg = ds.to_svg(chart)
                self.assertIn(svg, ds.to_html(chart))
                root = ET.fromstring(svg)
                ticks = root.findall('{*}text')
                self.assertEqual(len(ticks), 11)
                previous = 0
                for i, tick in enumerate(ticks):
                    self.assertEqual(tick.get('text-anchor'), 'middle')
                    self.assertEqual(tick.get('lengthAdjust'), 'spacingAndGlyphs')
                    width = float(tick.get('textLength'))
                    self.assertGreaterEqual(width, 6 * len(tick.text))
                    center = float(tick.get('x'))
                    self.assertGreater(center - width / 2, previous)
                    previous = center + width / 2
                    self.assertLess(previous, float(root.get('width')))
                    self.assertEqual(tick.findtext('{*}title'), str(chart.end * i / 10))
                if chart is sparse:
                    self.assertEqual(ticks[-1].text, '5000005')

    def test_subframe_rig_duration_sets_last_tick_and_terminal_key(self):
        rig = {'duration': 0.02, 'fps': 24,
               'tracks': [{'target': 'joint', 'path': 'rotation', 'times': [0, 0.02]}]}
        root = ET.fromstring(ds.to_svg(ds.from_rig_clip(rig)))
        tick = root.findall('{*}text')[-1]
        self.assertEqual((tick.text, tick.get('x')), ('12/25', '1420'))
        key = root.findall('.//*[@data-kind="key"]')[-1]
        self.assertEqual((key.get('data-frame'), key.get('points').split(',')[0]), ('12/25', '1420'))
        empty = ET.fromstring(ds.to_svg(ds.Chart(end=Fraction(0))))
        self.assertEqual(empty.findall('{*}text')[-1].text, '1')

    def test_sparse_adjacent_spans_keep_visible_hover_targets(self):
        starts = (0, 5000001, 5000003)
        placements = [{'actor_id': 'actor', 'start_frame': start, 'duration_frames': 2,
                       'clip': {'id': str(start)}} for start in starts]
        placements[0]['weight_track'] = {'id': 'fade', 'keys': [{'time': {'frame': 1}}]}
        sequence = {'total_frames': 5000005, 'shots': [{'clip_placements': placements}]}
        clip = {'duration_frames': 5000005, 'contacts': [
            {'id': str(start), 'start_frame': start, 'end_frame': start + 2} for start in starts]}
        for chart, kind in [(ds.from_animation3d_sequence(sequence), 'clip'),
                            (ds.from_animation3d_clip(clip), 'contact')]:
            with self.subTest(kind=kind):
                svg = ds.to_svg(chart)
                self.assertIn(svg, ds.to_html(chart))
                bars = ET.fromstring(svg).findall(f'.//{{*}}rect[@data-kind="{kind}"]')
                self.assertEqual(len(bars), 3)
                if kind == 'clip':
                    key = ET.fromstring(svg).find('.//*[@data-kind="key"]')
                    key_top = int(key.get('points').split()[0].split(',')[1])
                    self.assertGreaterEqual(key_top, int(bars[0].get('y')) + int(bars[0].get('height')))
                for bar, start in zip(bars, starts):
                    self.assertEqual((bar.get('data-frame'), bar.get('data-end')), (str(start), str(start + 2)))
                    self.assertIn(f'{kind}: {start} ', bar.find('{*}title').text)
                    width = float(bar.get('width'))
                    self.assertGreaterEqual(width, 12)
                    self.assertLessEqual(float(bar.get('x')) + width, ds.LEFT + ds.PLOT_WIDTH)
                self.assertEqual(bars[0].get('y'), bars[1].get('y'))
                self.assertNotEqual(bars[1].get('y'), bars[2].get('y'))

    def test_nearby_keys_use_rendered_width_and_reuse_rows(self):
        keys = [{'time': {'frame': frame, 'subframe_ticks': tick}}
                for frame, tick in [(1, 0), (1, 1), (20, 0), (31, 0)]]
        chart = ds.from_animation3d_clip({'duration_frames': 3000,
                                          'tracks': [{'id': 'turn', 'keys': keys}]})
        svg = ds.to_svg(chart)
        polygons = ET.fromstring(svg).findall('.//{*}polygon')
        self.assertEqual([p.get('data-frame') for p in polygons], ['1', '1000001/1000000', '20', '31'])
        vertices = [[tuple(map(float, pair.split(','))) for pair in p.get('points').split()]
                    for p in polygons]
        self.assertEqual(vertices[0][0][0], vertices[1][0][0])
        self.assertEqual(len({v[0][1] for v in vertices[:3]}), 3)
        self.assertIn(vertices[3][0][1], {v[0][1] for v in vertices[:2]})
        self.assertIn(svg, ds.to_html(chart))

    def assert_independent_lanes(self, chart, expected):
        svg = ds.to_svg(chart)
        groups = ET.fromstring(svg).findall('{*}g')
        page = ds.to_html(chart)
        self.assertIn(svg, page)
        self.assertCountEqual([tuple(m.get('data-kind') for m in g.findall('*[@data-kind]'))
                               for g in groups], expected)
        self.assertEqual(len({g.get('data-lane') for g in groups}), len(expected))
        self.assertEqual(len({g.find('{*}text').text for g in groups}), len(expected))
        for g in groups:
            control = f'data-lane="{g.get("data-lane")}"> {g.find("{*}text").text}</label>'
            self.assertEqual(page.count(control), 1)

    def test_track_names_do_not_control_events_or_contacts(self):
        clip = {'duration_frames': 24, 'tracks': [{'id': 'Events'}, {'id': 'Contacts'}],
                'events': [{'type': 'marker', 'frame': 1}],
                'contacts': [{'start_frame': 1, 'end_frame': 2}]}
        self.assert_independent_lanes(ds.from_animation3d_clip(clip),
                                      [('clip',), ('clip',), ('marker',), ('contact',)])

    def test_production_ids_do_not_merge_with_other_roles(self):
        keys = {'keys': [{'frame': 0}]}
        scene = {'shots': [{'duration_frames': 2, 'camera': keys,
                            'instances': [{'id': 'Camera', 'tracks': keys},
                                          {'id': 'Cuts', 'tracks': keys}],
                            'props': [{'id': 'Camera', 'ownership': [{'frame': 1}]}]},
                           {'id': 'next', 'duration_frames': 2}]}
        self.assert_independent_lanes(ds.from_production([scene]),
                                      [('key',), ('key',), ('key',), ('handoff',), ('cut',)])

    def test_sequence_actor_does_not_control_markers(self):
        placement = {'actor_id': 'Events', 'start_frame': 0, 'duration_frames': 2, 'clip': 'walk'}
        sequence = {'total_frames': 2, 'shots': [{'clip_placements': [placement]}],
                    'markers': [{'type': 'marker', 'frame': 1}]}
        self.assert_independent_lanes(ds.from_animation3d_sequence(sequence), [('clip',), ('marker',)])

    def test_overlapping_contacts_have_separate_hover_targets(self):
        animations = Path(ds.__file__).resolve().parents[1] / 'examples' / 'rig-3d'
        crouch = ds.read_json(next((animations / 'humanoid/animations').glob('crouch-*.json')))
        plants = ['leg.left-plant', 'leg.right-plant']
        clip = {'duration_frames': 24, 'tracks': [], 'contacts': [
            {'id': plant, 'start_frame': 0, 'end_frame': 24} for plant in plants]}
        for chart in (ds.from_rig_clip(crouch), ds.from_animation3d_clip(clip)):
            with self.subTest(lane=chart.lanes[0].label):
                svg = ds.to_svg(chart)
                root = ET.fromstring(svg)
                bars = root.findall('.//{*}rect[@data-kind="contact"]')
                self.assertCountEqual([bar.find('{*}title').text for bar in bars],
                                      [f'contact: {plant} (0–24)' for plant in plants])
                first, second = sorted(int(bar.get('y')) for bar in bars)
                self.assertGreaterEqual(second - first, int(bars[0].get('height')))
                self.assertLessEqual(second + int(bars[0].get('height')), int(root.get('height')))
                self.assertIn(svg, ds.to_html(chart))

    def test_production_contacts_reuse_rows_after_partial_overlap(self):
        clip = {'id': 'walk', 'version': '1', 'duration_frames': 12, 'contacts': [
            {'kind': 'foot', 'component': foot, 'anchor': 'toe', 'target': 'ground',
             'start_frame': start, 'end_frame': end}
            for foot, start, end in [('right', 4, 10), ('left', 0, 6), ('left', 6, 12)]]}
        instance = {'id': 'actor', 'clips': [{'clip': 'walk@1', 'start_frame': 0, 'end_frame': 12}]}
        scene = {'shots': [{'duration_frames': 12, 'instances': [instance]}]}
        root = ET.fromstring(ds.to_svg(ds.from_production([scene], [clip])))
        bars = {bar.get('data-frame'): bar for bar in root.findall('.//*[@data-kind="contact"]')}
        self.assertNotEqual(bars['0'].get('y'), bars['4'].get('y'))
        self.assertEqual(bars['0'].get('y'), bars['6'].get('y'))
        self.assertIn('right', bars['4'].find('{*}title').text)

    def test_simultaneous_rig_events_identify_each_paw_and_value(self):
        animations = Path(ds.__file__).resolve().parents[1] / 'examples/rig-3d/quadruped/animations'
        walk = ds.read_json(next(animations.glob('walk-*.json')))
        walk['events'][0]['value'] = 'soft & slow'
        chart = ds.from_rig_clip(walk)
        svg = ds.to_svg(chart)
        marks = ET.fromstring(svg).findall('.//*[@data-kind="foot_contact"][@data-frame="0"]')
        self.assertEqual(len({m.get('points') for m in marks}), 4)
        titles = [m.find('{*}title').text for m in marks]
        for paw in ('front.left', 'front.right', 'rear.left', 'rear.right'):
            self.assertTrue(any('paw.' + paw in title for title in titles))
        self.assertTrue(any('soft & slow' in title and 'paw.front.left' in title for title in titles))
        self.assertIn(svg, ds.to_html(chart))

    def test_coincident_markers_in_clips_and_sequences(self):
        events = [{'type': 'marker', 'frame': 1, 'name': name} for name in ('a', 'b')]
        for chart in (ds.from_animation3d_clip({'duration_frames': 2, 'events': events}),
                      ds.from_animation3d_sequence({'total_frames': 2, 'shots': [], 'markers': events})):
            root = ET.fromstring(ds.to_svg(chart))
            marks = root.findall('.//*[@data-kind="marker"]')
            self.assertEqual(len({m.get('points') for m in marks}), 2)

    def test_subrows_count_toward_chart_limit(self):
        marker = {'type': 'marker', 'frame': 1, 'name': 'beat'}
        chart = ds.from_animation3d_clip({'duration_frames': 2, 'tracks': [],
                                          'events': [marker] * ds.MAX_LANES})
        with self.assertRaisesRegex(ValueError, 'Too many chart rows'):
            ds.to_svg(chart)

    def test_event_only_clip_keeps_named_duration(self):
        clip = {'id': 'cue', 'name': 'Opening cue', 'duration_frames': 24, 'tracks': [],
                'events': [{'id': 'beat', 'type': 'marker', 'frame': 12, 'name': 'Beat'}]}
        chart = ds.from_animation3d_clip(clip)
        svg = ds.to_svg(chart)
        root = ET.fromstring(svg)
        bar, = root.findall('.//{*}rect[@data-kind="clip"]')
        self.assertEqual((bar.get('data-frame'), bar.get('data-end')), ('0', '24'))
        self.assertIn('Opening cue', bar.find('{*}title').text)
        marker = root.find('.//*[@data-kind="marker"]')
        self.assertEqual(marker.get('data-frame'), '12')
        self.assertIn('Beat', marker.find('{*}title').text)
        self.assertIn(svg, ds.to_html(chart))

    def test_sequence_shots_show_scene_spans_and_keep_cuts(self):
        example = Path(ds.__file__).resolve().parents[1] / 'examples/animation3d-contracts/sequence.json'
        sequence = ds.read_json(example)
        first, = sequence['shots']
        later = dict(first, id='return', scene_id='garden', start_frame=24, duration_frames=12)
        extended = dict(sequence, shots=[first, later], total_frames=36)
        opening = ('0', '24', 'shot: shot / scene (0–24)')
        closing = ('24', '36', 'shot: return / garden (24–36)')
        for source, expected, cuts in [(sequence, [opening], []), (extended, [opening, closing], ['24'])]:
            with self.subTest(frames=source['total_frames']):
                chart = ds.from_animation3d_sequence(source)
                svg = ds.to_svg(chart)
                page = ds.to_html(chart)
                self.assertIn(svg, page)
                root = ET.fromstring(svg)
                lanes = {g.findtext('{*}text'): g for g in root.findall('{*}g')}
                self.assertIn('Shots', lanes)
                lane = lanes['Shots']
                self.assertIn(f'data-lane="{lane.get("data-lane")}"> Shots</label>', page)
                bars = lane.findall('{*}rect[@data-kind="shot"]')
                self.assertEqual([(b.get('data-frame'), b.get('data-end'), b.findtext('{*}title'))
                                  for b in bars], expected)
                markers = root.findall('.//*[@data-kind="cut"]')
                self.assertEqual([m.get('data-frame') for m in markers], cuts)
                if cuts:
                    self.assertEqual(lanes['Cuts'].findall('*[@data-kind="cut"]'), markers)
                    self.assertEqual(markers[0].get('x1'), bars[1].get('x'))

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
        self.assertEqual([lane.label for lane in chart.lanes],
                         ['Shots', 'Layer: background', 'background / Layer: background'])
        mark, = chart.lanes[1].marks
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

    def test_sequence_placement_blends_use_sequence_boundaries(self):
        walk = {'id': 'walk', 'clip': {'id': 'walk'}, 'layer_id': 'body', 'enabled': True,
                'start_frame': 0, 'duration_frames': 12, 'blend_in_frames': 2, 'blend_out_frames': 2}
        turn = dict(walk, id='turn', clip={'id': 'turn'}, actor_id='Milo', start_frame=15,
                    blend_in_frames=3, blend_out_frames=1, source_in_frame=5,
                    playback_rate={'numerator': 2, 'denominator': 1})
        still = dict(walk, id='still', start_frame=27, blend_in_frames=0, blend_out_frames=0)
        sequence = {'total_frames': 39, 'shots': [
            {'id': 'a', 'start_frame': 0, 'duration_frames': 12, 'clip_placements': [walk]},
            {'id': 'b', 'start_frame': 12, 'duration_frames': 27,
             'clip_placements': [turn, still, dict(turn, id='off', enabled=False)]}]}
        chart = ds.from_animation3d_sequence(sequence)
        svg = ds.to_svg(chart)
        self.assertIn(svg, ds.to_html(chart))
        bars = [(lane.findtext('{*}text'), bar.get('data-kind'), bar.get('data-frame'), bar.get('data-end'))
                for lane in ET.fromstring(svg).findall('{*}g') for bar in lane.findall('{*}rect')]
        self.assertCountEqual(bars, [
            ('Shots', 'shot', '0', '12'),
            ('Shots', 'shot', '12', '39'),
            ('Layer: body', 'clip', '0', '12'),
            ('Layer: body', 'blend_in', '0', '2'),
            ('Layer: body', 'blend_out', '10', '12'),
            ('Milo / Layer: body', 'clip', '15', '27'),
            ('Milo / Layer: body', 'blend_in', '15', '18'),
            ('Milo / Layer: body', 'blend_out', '26', '27'),
            ('Layer: body', 'clip', '27', '39')])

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

    def test_production_placement_transitions_use_shot_origin_with_or_without_clips(self):
        placements = [
            {'clip': 'walk@1', 'start_frame': 2, 'end_frame': 8,
             'transition': {'kind': 'cut', 'frames': 0}},
            {'clip': 'walk@1', 'start_frame': 8, 'end_frame': 14,
             'transition': {'kind': 'interpolate', 'frames': 2}},
            {'clip': 'walk@1', 'start_frame': 14, 'end_frame': 20,
             'transition': {'kind': 'cut', 'frames': 0}},
        ]
        scene = {'shots': [
            {'id': 'intro', 'duration_frames': 144},
            {'id': 'exchange', 'duration_frames': 168},
            {'id': 'departure', 'duration_frames': 20,
             'instances': [{'id': 'Milo', 'clips': placements}]},
        ]}
        clip = {'id': 'walk', 'version': '1', 'duration_frames': 3, 'mode': 'loop',
                'tracks': {'root': {'keys': [{'frame': 0}]}}}
        for clips in ([], [clip]):
            with self.subTest(loaded=bool(clips)):
                chart = ds.from_production([scene], clips)
                svg = ds.to_svg(chart)
                self.assertIn(svg, ds.to_html(chart))
                root = ET.fromstring(svg)
                cuts = {lane.find('{*}text').text:
                        [mark.get('data-frame') for mark in lane.findall("{*}line[@data-kind='cut']")]
                        for lane in root.findall('{*}g')}
                self.assertEqual(cuts, {'Cuts': ['144', '312'], 'Milo': ['314', '326']})
                blends = [(lane.findtext('{*}text'), bar.get('data-frame'), bar.get('data-end'))
                          for lane in root.findall('{*}g')
                          for bar in lane.findall('{*}rect[@data-kind="interpolate"]')]
                self.assertEqual(blends, [('Milo', '320', '322')])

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

    def test_audio_and_mouth_cues_use_independent_shot_offsets(self):
        dialogue = {'id': 'facial-dialogue', 'duration_frames': 48,
                    'instances': [{'id': 'a', 'tracks': {'mouth': {'keys': [{'frame': 8}]}}},
                                  {'id': 'b'}],
                    'audio': [
                        {'id': 'cue-a', 'speaker': 'a', 'start_frame': 8, 'duration_frames': 18,
                         'mouth_cues': [{'start_frame': 8, 'end_frame': 16, 'shape': 'open'},
                                        {'start_frame': 20, 'end_frame': 26, 'shape': 'open'}]},
                        {'id': 'cue-b', 'speaker': 'b', 'start_frame': 30, 'duration_frames': 12,
                         'mouth_cues': [{'start_frame': 30, 'end_frame': 40, 'shape': 'round'}]},
                        {'id': 'bell', 'speaker': None, 'start_frame': 8, 'duration_frames': 2,
                         'mouth_cues': []}]}
        chart = ds.from_production([{'shots': [{'id': 'intro', 'duration_frames': 192}, dialogue]}])
        svg = ds.to_svg(chart)
        page = ds.to_html(chart)
        self.assertIn(svg, page)
        root = ET.fromstring(svg)
        self.assertEqual([m.get('data-frame') for m in root.findall('.//*[@data-kind="key"]')], ['200'])
        bars = [(g.findtext('{*}text'), b.get('data-kind'), b.get('data-frame'), b.get('data-end'),
                 b.findtext('{*}title')) for g in root.findall('{*}g') for b in g.findall('{*}rect')]
        self.assertCountEqual(bars, [
            ('Audio: a', 'audio', '200', '218', 'audio: cue-a / speaker a (200–218)'),
            ('Audio: a', 'mouth_cue', '200', '208', 'mouth_cue: cue-a / speaker a / open (200–208)'),
            ('Audio: a', 'mouth_cue', '212', '218', 'mouth_cue: cue-a / speaker a / open (212–218)'),
            ('Audio: b', 'audio', '222', '234', 'audio: cue-b / speaker b (222–234)'),
            ('Audio: b', 'mouth_cue', '222', '232', 'mouth_cue: cue-b / speaker b / round (222–232)'),
            ('Audio (no speaker)', 'audio', '200', '202', 'audio: bell (200–202)')])
        for speaker in ('a', 'b'):
            self.assertIn(f'> Audio: {speaker}</label>', page)

    def hold_clip(self):
        return {'id': 'reg-hold', 'version': '1.0.0', 'duration_frames': 12, 'mode': 'hold',
                'completion': 'hold', 'events': [{'type': 'marker', 'frame': 0, 'id': 'entered'}],
                'root': {'offset': {'keys': [{'frame': 0}, {'frame': 6}]}},
                'contacts': [{'start_frame': 0, 'end_frame': 12, 'kind': 'hand'},
                             {'start_frame': 4, 'end_frame': 12, 'kind': 'foot'}],
                'full_frames': [
                    {'start_frame': 0, 'end_frame': 4, 'image': {'path': 'first.png'}},
                    {'start_frame': 4, 'end_frame': 12, 'image': {'path': 'later.png'}}]}

    def test_gap_starts_with_drawing_and_contact_at_elapsed_duration(self):
        clip = {'id': 'tumble', 'version': '1', 'duration_frames': 36,
                'mode': 'once', 'completion': 'exit',
                'full_frames': [{'start_frame': 12, 'end_frame': 18, 'image': {'path': 'pose.png'}},
                                {'start_frame': 18, 'end_frame': 24, 'image': {'path': 'next.png'}}],
                'contacts': [{'start_frame': 0, 'end_frame': 12, 'kind': 'foot'},
                             {'start_frame': 12, 'end_frame': 18, 'kind': 'hand'}],
                'events': [{'frame': 12, 'type': 'marker', 'id': 'tumble'}]}
        actor = {'id': 'actor', 'clips': [{'clip': 'tumble@1', 'start_frame': 0, 'end_frame': 12}]}
        scene = {'shots': [{'duration_frames': 36, 'instances': [actor]},
                           {'id': 'next', 'duration_frames': 5}]}
        chart = ds.from_production([scene], [clip])
        svg = ds.to_svg(chart)
        self.assertIn(svg, ds.to_html(chart))
        marks = ET.fromstring(svg).findall('.//*[@data-kind]')
        self.assertCountEqual([m.findtext('{*}title') for m in marks], [
            'clip: tumble@1 (0–12)', 'contact: foot (0–12)', 'contact: hand (12–36)',
            'full_frame: pose.png (12–36)', 'cut: next (36)'])

    def test_gap_uses_loop_wrap_and_visibility_until_next_placement(self):
        clip = dict(self.hold_clip(), mode='loop', completion='loop')
        visible = {'interpolation': 'step', 'keys': [
            {'frame': 0, 'value': True}, {'frame': 15, 'value': False},
            {'frame': 17, 'value': True}, {'frame': 20, 'value': False},
            {'frame': 22, 'value': True}]}
        actor = {'id': 'actor', 'tracks': {'root': {'visible': visible}}, 'clips': [
            {'clip': 'reg-hold@1.0.0', 'start_frame': 3, 'end_frame': 15},
            {'clip': 'idle@1', 'start_frame': 25, 'end_frame': 30}]}
        scene = {'shots': [{'id': 'intro', 'duration_frames': 20},
                           {'id': 'action', 'duration_frames': 30, 'instances': [actor]}]}
        idle = {'id': 'idle', 'version': '1', 'duration_frames': 5, 'mode': 'hold'}
        chart = ds.from_production([scene], [clip, idle])
        marks = next(lane.marks for lane in chart.lanes if lane.label == 'actor')
        self.assertEqual([(m.label, m.start, m.end) for m in marks if m.kind == 'full_frame'], [
            ('first.png', 23, 27), ('later.png', 27, 35),
            ('first.png', 37, 40), ('first.png', 42, 45)])
        self.assertCountEqual([(m.label, m.start, m.end) for m in marks if m.kind == 'contact'],
                              [('hand', 23, 35), ('foot', 27, 35), ('hand', 35, 45)])
        self.assertEqual([m.start for m in marks if m.kind == 'marker'], [23])
        self.assertEqual([m.start for m in marks if m.label == 'clip key'], [23, 29])

    def test_placed_hold_samples_frame_zero_for_the_whole_placement(self):
        clip = self.hold_clip()
        for end in (36, 42, 54):
            with self.subTest(end=end):
                placement = {'clip': 'reg-hold@1.0.0', 'start_frame': 10, 'end_frame': end - 20}
                scene = {'shots': [{'id': 'intro', 'duration_frames': 20},
                                   {'id': 'hold', 'duration_frames': 40,
                                    'instances': [{'id': 'actor', 'clips': [placement]}]}]}
                chart = ds.from_production([scene], [clip])
                svg = ds.to_svg(chart)
                self.assertIn(svg, ds.to_html(chart))
                marks = ET.fromstring(svg).findall('.//*[@data-kind]')
                self.assertCountEqual([m.findtext('{*}title') for m in marks], [
                    'cut: hold (20)', f'clip: reg-hold@1.0.0 (30–{end})',
                    f'contact: hand (30–{end})', f'full_frame: first.png (30–{end})',
                    f'contact: hand ({end}–60)', f'full_frame: first.png ({end}–60)',
                    'key: clip key (30)', 'marker: entered (30)'])

    def test_exit_hold_ends_drawing_without_shortening_placement(self):
        clip = dict(self.hold_clip(), completion='exit')
        for end, drawing_end in [(9, 9), (15, 15), (27, 15)]:
            with self.subTest(end=end):
                placement = {'clip': 'reg-hold@1.0.0', 'start_frame': 3, 'end_frame': end}
                scene = {'shots': [{'duration_frames': 30, 'instances': [
                    {'id': 'actor', 'clips': [placement]}]}]}
                chart = ds.from_production([scene], [clip])
                svg = ds.to_svg(chart)
                self.assertIn(svg, ds.to_html(chart))
                root = ET.fromstring(svg)
                self.assertEqual(root.find('.//*[@data-kind="clip"]').get('data-end'), str(end))
                contacts = root.findall('.//*[@data-kind="contact"]')
                self.assertEqual([m.findtext('{*}title') for m in contacts],
                                 [f'contact: hand (3–{end})', f'contact: hand ({end}–30)'])
                drawings = root.findall('.//*[@data-kind="full_frame"]')
                expected = [f'full_frame: first.png (3–{drawing_end})']
                if end < 15:
                    expected.append(f'full_frame: first.png ({end}–30)')
                self.assertEqual([m.findtext('{*}title') for m in drawings], expected)

    def test_exit_drawings_follow_shot_visibility_override(self):
        visible = {'interpolation': 'step', 'keys': [
            {'frame': 0, 'value': True}, {'frame': 12, 'value': False}, {'frame': 18, 'value': True}]}
        actor = {'id': 'actor', 'tracks': {'root': {'visible': visible}},
                 'clips': [{'clip': 'reg-hold@1.0.0', 'start_frame': 3, 'end_frame': 27}]}
        scene = {'shots': [{'id': 'intro', 'duration_frames': 20},
                           {'id': 'action', 'duration_frames': 30, 'instances': [actor]}]}
        for mode, expected in [
            ('hold', [('first.png', 23, 32), ('first.png', 38, 47), ('first.png', 47, 50)]),
            ('once', [('first.png', 23, 27), ('later.png', 27, 32), ('later.png', 38, 47),
                      ('later.png', 47, 50)]),
        ]:
            with self.subTest(mode=mode):
                clip = dict(self.hold_clip(), mode=mode, completion='exit')
                chart = ds.from_production([scene], [clip])
                marks = next(lane.marks for lane in chart.lanes if lane.label == 'actor')
                self.assertEqual([(m.label, m.start, m.end) for m in marks if m.kind == 'full_frame'],
                                 expected)
                contacts = [('hand', 23, 47), ('hand', 47, 50)]
                if mode == 'once':
                    contacts.extend([('foot', 27, 47), ('foot', 47, 50)])
                self.assertCountEqual([(m.label, m.start, m.end) for m in marks if m.kind == 'contact'],
                                      contacts)

    def test_cli_standalone_hold_keeps_authored_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / 'clip.json').write_text(json.dumps(self.hold_clip()), encoding='utf-8')
            subprocess.run([sys.executable, ds.__file__, base / 'clip.json', '--format', 'production-clip',
                            '--svg', base / 'out.svg', '--html', base / 'out.html'], check=True)
            svg = (base / 'out.svg').read_text(encoding='utf-8')
            self.assertIn(svg, (base / 'out.html').read_text(encoding='utf-8'))
            marks = ET.fromstring(svg).findall('.//*[@data-kind]')
            self.assertCountEqual([m.findtext('{*}title') for m in marks], [
                'clip: reg-hold@1.0.0 (0–12)', 'contact: hand (0–12)', 'contact: foot (4–12)',
                'full_frame: first.png (0–4)', 'full_frame: later.png (4–12)',
                'key: clip key (0)', 'key: clip key (6)', 'marker: entered (0)'])

    def test_long_once_placement_respects_completion_without_replaying_events(self):
        scene = {'shots': [{'duration_frames': 30, 'instances': [{'id': 'actor', 'clips': [
            {'clip': 'reg-hold@1.0.0', 'start_frame': 3, 'end_frame': 27}]}]}]}
        for completion, expected in [
            ('hold', [('first.png', 3, 7), ('later.png', 7, 27), ('later.png', 27, 30)]),
            ('return-to-start', [('first.png', 3, 7), ('later.png', 7, 15), ('first.png', 15, 27),
                                 ('first.png', 27, 30)]),
            ('exit', [('first.png', 3, 7), ('later.png', 7, 15)]),
        ]:
            with self.subTest(completion=completion):
                clip = dict(self.hold_clip(), mode='once', completion=completion)
                clip['contacts'].append({'start_frame': 2, 'end_frame': 11, 'kind': 'foot'})
                marks = ds.from_production([scene], [clip]).lanes[0].marks
                self.assertCountEqual([(m.label, m.start, m.end) for m in marks if m.kind == 'full_frame'],
                                      expected)
                contacts = [('hand', 3, 27), ('foot', 5, 14), ('hand', 27, 30)]
                if completion == 'return-to-start':
                    contacts.append(('foot', 7, 15))
                else:
                    contacts.extend([('foot', 7, 27), ('foot', 27, 30)])
                self.assertCountEqual([(m.label, m.start, m.end) for m in marks if m.kind == 'contact'],
                                      contacts)
                self.assertEqual([m.start for m in marks if m.kind == 'marker'], [3])

    def test_full_frame_drawings_repeat_and_clip_on_the_instance_lane(self):
        clip = {'id': 'reg-full-frame', 'version': '1.0.0', 'duration_frames': 36,
                'mode': 'loop', 'full_frames': [
                    {'start_frame': 12, 'end_frame': 18, 'image': {'path': 'art/full-pose-a.png'}},
                    {'start_frame': 18, 'end_frame': 24, 'image': {'path': 'art/full-pose-b.png'}}]}
        instance = {'id': 'actor', 'clips': [
            {'clip': 'reg-full-frame@1.0.0', 'start_frame': 3, 'end_frame': 54},
            {'clip': 'reg-full-frame@1.0.0', 'start_frame': 60, 'end_frame': 78}]}
        scene = {'shots': [{'id': 'intro', 'duration_frames': 10},
                           {'id': 'tumble', 'duration_frames': 80, 'instances': [instance]}]}
        chart = ds.from_production([scene], [clip])
        svg = ds.to_svg(chart)
        self.assertIn(svg, ds.to_html(chart))
        lane = next(g for g in ET.fromstring(svg).findall('{*}g') if g.findtext('{*}text') == 'actor')
        bars = lane.findall('{*}rect[@data-kind="full_frame"]')
        self.assertEqual([(b.get('data-frame'), b.get('data-end'), b.findtext('{*}title'))
                          for b in bars], [
            ('25', '31', 'full_frame: art/full-pose-a.png (25–31)'),
            ('31', '37', 'full_frame: art/full-pose-b.png (31–37)'),
            ('61', '64', 'full_frame: art/full-pose-a.png (61–64)'),
            ('64', '70', 'full_frame: art/full-pose-a.png (64–70)'),
            ('82', '88', 'full_frame: art/full-pose-a.png (82–88)'),
            ('88', '90', 'full_frame: art/full-pose-b.png (88–90)')])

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

    def test_cli_full_frame_drawings_keep_local_frames_alongside_keys(self):
        clip = {'id': 'reg-full-frame', 'version': '1.0.0', 'duration_frames': 36,
                'mode': 'once', 'root': {'offset': {'keys': [{'frame': 0}, {'frame': 12}]}},
                'events': [{'type': 'marker', 'frame': 12, 'id': 'tumble'}],
                'full_frames': [
                    {'start_frame': 12, 'end_frame': 18, 'image': {'path': 'a/pose.png'}},
                    {'start_frame': 18, 'end_frame': 24, 'image': {'path': 'b/pose.png'}}]}
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / 'clip.json').write_text(json.dumps(clip), encoding='utf-8')
            subprocess.run([sys.executable, ds.__file__, base / 'clip.json', '--format', 'production-clip',
                            '--svg', base / 'out.svg', '--html', base / 'out.html'], check=True)
            svg = (base / 'out.svg').read_text(encoding='utf-8')
            self.assertIn(svg, (base / 'out.html').read_text(encoding='utf-8'))
            root = ET.fromstring(svg)
            self.assertIsNotNone(root.find('.//*[@data-kind="key"][@data-frame="0"]'))
            bars = root.findall('.//{*}rect[@data-kind="full_frame"]')
            self.assertEqual([b.findtext('{*}title') for b in bars],
                             ['full_frame: a/pose.png (12–18)', 'full_frame: b/pose.png (18–24)'])
            points = root.findall('.//{*}polygon[@data-frame="12"]')
            self.assertEqual(len(points), 2)
            bottom = int(bars[0].get('y')) + int(bars[0].get('height'))
            for point in points:
                self.assertGreaterEqual(int(point.get('points').split()[0].split(',')[1]), bottom)

    def test_cli_rig_fractional_ticks_preserve_exact_frames(self):
        duration = 0.3333333333333333
        clip = {'duration': duration, 'fps': 24,
                'tracks': [{'target': 'joint', 'path': 'rotation', 'times': [0, duration]}]}
        exact_end = str(Fraction('0.3333333333333333') * 24)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / 'clip.json'
            source.write_text(json.dumps(clip), encoding='utf-8')
            svg_path, html_path = base / 'out.svg', base / 'out.html'
            result = subprocess.run([sys.executable, ds.__file__, source, '--format', 'rig-clip',
                                     '--svg', svg_path, '--html', html_path],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            svg = svg_path.read_text(encoding='utf-8')
            self.assertIn(svg, html_path.read_text(encoding='utf-8'))
            root = ET.fromstring(svg)
            tick = root.findall('{*}text')[-1]
            self.assertEqual(tick.text, '≈8')
            self.assertEqual(tick.findtext('{*}title'), exact_end)
            self.assertIsNotNone(root.find(f'.//*[@data-kind="key"][@data-frame="{exact_end}"]'))

    def test_production_coincident_keys_merge_across_tracks_and_boundaries(self):
        frame_keys = [{'frame': f} for f in range(13)]
        body = {f'part-{i}': {'offset': {'keys': frame_keys}, 'rotation': {'keys': frame_keys}}
                for i in range(16)}
        clip = {'id': 'walk', 'version': '1', 'duration_frames': 12, 'mode': 'loop',
                'root': {'offset': {'keys': [{'frame': 0}, {'frame': 12}]}},
                'tracks': {'body': body}}
        instance_tracks = {
            'body': {'head': {'rotation': {'keys': [{'frame': 0}, {'frame': 36}]}}},
            'face': {'eyes': {'drawing': {'keys': [{'frame': 0}, {'frame': 36}]}}},
            'mouth': {'mouth': {'drawing': {'keys': [{'frame': 0}]}}},
        }
        camera = {'position': {'keys': [{'frame': 0}, {'frame': 36}]},
                  'zoom': {'keys': [{'frame': 0}, {'frame': 36}]}}
        prop = {'id': 'cup', 'tracks': {
            'position': {'keys': [{'frame': 0}, {'frame': 36}]},
            'rotation': {'keys': [{'frame': 0}, {'frame': 36}]}}}
        placements = [{'clip': 'walk@1', 'start_frame': 0, 'end_frame': 24},
                      {'clip': 'walk@1', 'start_frame': 24, 'end_frame': 36}]
        shot = {'id': 'a', 'duration_frames': 36, 'camera': camera, 'props': [prop],
                'instances': [{'id': 'actor', 'tracks': instance_tracks, 'clips': placements}]}
        second_tracks = {
            'body': {'head': {'rotation': {'keys': [{'frame': 0}, {'frame': 12}]}}},
            'face': {'eyes': {'drawing': {'keys': [{'frame': 0}, {'frame': 12}]}}},
        }
        second = {'id': 'b', 'duration_frames': 12, 'camera': {'position': {'keys': [{'frame': 0}]},
                                                               'zoom': {'keys': [{'frame': 0}]}},
                  'props': [{'id': 'cup', 'tracks': {'position': {'keys': [{'frame': 0}]},
                                                     'rotation': {'keys': [{'frame': 0}]}}}],
                  'instances': [{'id': 'actor', 'tracks': second_tracks,
                                 'clips': [{'clip': 'walk@1', 'start_frame': 0, 'end_frame': 12}]}]}
        chart = ds.from_production([{'shots': [shot, second]}], [clip])
        svg = ds.to_svg(chart)
        self.assertIn(svg, ds.to_html(chart))
        lanes = {g.findtext('{*}text'): g for g in ET.fromstring(svg).findall('{*}g')}

        actor_keys = [(p.get('data-frame'), p.findtext('{*}title'))
                      for p in lanes['actor'].findall('{*}polygon[@data-kind="key"]')]
        self.assertEqual(len(actor_keys), len(set(actor_keys)))
        self.assertEqual([f for f, t in actor_keys if t.startswith('key: clip key ')],
                         [str(f) for f in range(49)])
        self.assertEqual([f for f, t in actor_keys if t.startswith('key: instance key ')],
                         ['0', '36', '48'])

        for lane_name, label in [('Camera', 'camera key'), ('cup', 'prop key')]:
            lane = lanes[lane_name]
            self.assertEqual(len(lane.findall('{*}line')), 1)
            keys = [(p.get('data-frame'), p.findtext('{*}title'))
                    for p in lane.findall('{*}polygon[@data-kind="key"]')]
            self.assertEqual(keys, [('0', f'key: {label} (0)'), ('36', f'key: {label} (36)')])

        manual = ds.Chart(lanes=[ds.Lane('manual', [
            ds.Mark('key', Fraction(2), None, 'clip key'),
            ds.Mark('key', Fraction(2), None, 'clip key'),
        ])], end=Fraction(10))
        manual_root = ET.fromstring(ds.to_svg(manual))
        self.assertEqual(len(manual_root.findall('.//{*}polygon[@data-kind="key"]')), 1)

    def test_production_pilot_repeated_six_times_and_many_tracks_fit_limits(self):
        pilot = Path(ds.__file__).resolve().parents[1] / 'examples' / 'production-pilot'
        project = ds.read_ref(pilot, {'path': 'project.json'})
        scenes = [ds.read_ref(pilot, ref) for ref in project['scenes']]
        clips = [ds.read_ref(pilot, ref) for ref in project['clips']]

        with self.subTest(case='pilot'):
            single = ds.from_production(scenes, clips)
            single_svg = ds.to_svg(single)
            self.assertIn(single_svg, ds.to_html(single))
            single_lanes = {g.findtext('{*}text'): g for g in ET.fromstring(single_svg).findall('{*}g')}
            self.assertEqual(len(single_lanes['Camera'].findall('{*}line')), 1)
            for name in ('milo', 'luma'):
                keys = [(p.get('data-frame'), p.findtext('{*}title'))
                        for p in single_lanes[name].findall('{*}polygon[@data-kind="key"]')]
                self.assertEqual(len(keys), len(set(keys)))

        with self.subTest(case='pilot-x6'):
            repeated = ds.from_production(scenes * 6, clips)
            repeated_svg = ds.to_svg(repeated)
            self.assertIn(repeated_svg, ds.to_html(repeated))
            repeated_root = ET.fromstring(repeated_svg)
            self.assertEqual(repeated_root.findall('{*}text')[-1].text, '4176')

        with self.subTest(case='many-component-tracks'):
            # 40 components x 2 properties x 25 frames looped across 600 frames per actor
            # would exceed MAX_MARKS (50,000) if identical keys were counted per track.
            dense_keys = [{'frame': f} for f in range(25)]
            dense_clip = {'id': 'dense', 'version': '1', 'duration_frames': 24, 'mode': 'loop',
                          'tracks': {'body': {
                              f'comp-{i}': {'offset': {'keys': dense_keys}, 'rotation': {'keys': dense_keys}}
                              for i in range(40)}}}
            dense_scene = {'shots': [{'id': 'long', 'duration_frames': 600, 'instances': [
                {'id': actor, 'clips': [{'clip': 'dense@1', 'start_frame': 0, 'end_frame': 600}]}
                for actor in ('a', 'b')]}]}
            dense_chart = ds.from_production([dense_scene], [dense_clip])
            dense_svg = ds.to_svg(dense_chart)
            self.assertIn(dense_svg, ds.to_html(dense_chart))
            self.assertEqual(len(ET.fromstring(dense_svg).findall('.//{*}polygon[@data-kind="key"]')), 1202)

    def test_sequence_boundary_keys_merge_without_merging_subframes(self):
        override_a = {'id': 'turn', 'keys': [{'time': {'frame': 12}}]}
        override_b = {'id': 'turn', 'keys': [{'time': {'frame': 0}},
                                             {'time': {'frame': 0, 'subframe_ticks': 1}}]}
        weight_a = {'id': 'fade', 'keys': [{'time': {'frame': 12}}]}
        weight_b = {'id': 'fade', 'keys': [{'time': {'frame': 0}}]}
        seq = {'total_frames': 24, 'shots': [
            {'id': 'a', 'start_frame': 0, 'duration_frames': 12,
             'actor_overrides': {'Milo': [override_a]},
             'clip_placements': [{'id': 'p1', 'actor_id': 'Milo', 'layer_id': 'base',
                                  'start_frame': 0, 'duration_frames': 12,
                                  'clip': {'id': 'walk'}, 'weight_track': weight_a}]},
            {'id': 'b', 'start_frame': 12, 'duration_frames': 12,
             'actor_overrides': {'Milo': [override_b]},
             'clip_placements': [{'id': 'p2', 'actor_id': 'Milo', 'layer_id': 'base',
                                  'start_frame': 12, 'duration_frames': 12,
                                  'clip': {'id': 'walk'}, 'weight_track': weight_b}]},
        ]}
        svg = ds.to_svg(ds.from_animation3d_sequence(seq))
        lanes = {g.findtext('{*}text'): g for g in ET.fromstring(svg).findall('{*}g')}
        override_frames = [p.get('data-frame')
                           for p in lanes['Milo / Override: turn'].findall('{*}polygon[@data-kind="key"]')]
        self.assertEqual(override_frames, ['12', '12000001/1000000'])
        weight_frames = [p.get('data-frame')
                         for p in lanes['Milo / Layer: base'].findall('{*}polygon[@data-kind="key"]')]
        self.assertEqual(weight_frames, ['12'])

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
