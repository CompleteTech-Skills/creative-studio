"""Frame-exact conversion and production contract integration."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_lipsync_2d_export import export_eye_cues, export_mouth_cues
from production_contracts import load_project, validate_clip, validate_shot
from production_fixture import build_fixture_project
from production_performance import evaluate_clip


class MouthCueTests(unittest.TestCase):
    def export(self, tracks, **kwargs):
        options = dict(shape_mapping={'a': 'open', 'b': 'default'}, neutral='default',
                       fps=24, audio_start_frame=10, min_hold_frames=2)
        options.update(kwargs)
        return export_mouth_cues(tracks, **options)

    def test_holds_ties_silence_and_offset(self):
        self.assertEqual([{'start_frame': 10, 'end_frame': 16, 'shape': 'open'}],
                         self.export({'a': [1, 0, 1, 0, 1, 0], 'b': [0, 1, 0, 1, 0, 1]}))
        self.assertEqual([{'start_frame': 10, 'end_frame': 13, 'shape': 'open'},
                          {'start_frame': 13, 'end_frame': 16, 'shape': 'default'}],
                         self.export({'b': [0, 0, 0, 1, 1, 1], 'a': [1, 1, 1, 0, 0, 0]}))
        self.assertEqual([{'start_frame': 10, 'end_frame': 14, 'shape': 'default'}],
                         self.export({'a': [0]*4, 'b': [0]*4}))
        self.assertEqual([{'start_frame': 10, 'end_frame': 12, 'shape': 'open'}],
                         self.export({'b': [1, 1], 'a': [1, 1]}))
        self.assertEqual([{'start_frame': 10, 'end_frame': 15, 'shape': 'open'}],
                         self.export({'a': [1, 1, 1, 1, 0], 'b': [0, 0, 0, 0, 1]}))

    def test_initial_short_run_and_shared_drawings(self):
        self.assertEqual([{'start_frame': 10, 'end_frame': 12, 'shape': 'open'},
                          {'start_frame': 12, 'end_frame': 15, 'shape': 'default'}],
                         self.export({'a': [1, 0, 0, 0, 0], 'b': [0, 1, 1, 1, 1]}))
        self.assertEqual([{'start_frame': 10, 'end_frame': 14, 'shape': 'open'}],
                         self.export({'a': [1, 1, 0, 0], 'b': [0, 0, 1, 1]},
                                     shape_mapping={'a': 'open', 'b': 'open'}))

    def test_validation(self):
        for tracks, options in [({'a': [1]}, {}), ({'a': [1, 1], 'b': [0]}, {}),
                                ({'a': [float('nan'), 0]}, {}), ({'a': [float('inf'), 0]}, {}),
                                ({'a': [-.1, 0]}, {}), ({'a': [1.1, 0]}, {}),
                                ({'unknown': [1, 1]}, {}), ({}, {}),
                                ({'a': [1, 1]}, {'fps': 24.0}),
                                ({'a': [1, 1]}, {'audio_start_frame': -1}),
                                ({'a': [1, 1]}, {'min_hold_frames': 1})]:
            with self.subTest(tracks=tracks, options=options), self.assertRaises(ValueError):
                self.export(tracks, **options)

    def test_production_contract_and_incompatible_drawing(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = load_project(build_fixture_project(directory))
            shot = copy.deepcopy(bundle['shots']['exchange'])
            cues = self.export({'a': [1, 1, 1, 0, 0, 0], 'b': [0, 0, 0, 1, 1, 1]}, audio_start_frame=2)
            shot['audio'] = [{'id': 'line', 'file': {'path': 'audio.wav', 'sha256': '0' * 64},
                'start_frame': 2, 'duration_frames': 6, 'speaker': 'a', 'text': 'Fixture',
                'provenance': {'kind': 'fixture', 'origin': 'Test cue metadata', 'fixture': True},
                'gain': .5, 'mouth_cues': cues}]
            validate_shot(shot, bundle['characters'], bundle['clips'], bundle['props'], True)
            shot['audio'][0]['mouth_cues'][0]['shape'] = 'missing'
            with self.assertRaisesRegex(ValueError, 'compatible mouth drawing'):
                validate_shot(shot, bundle['characters'], bundle['clips'], bundle['props'], True)


class EyeSwapTests(unittest.TestCase):
    def export(self, weights, **kwargs):
        options = dict(open_drawing='eyes_open', closed_drawing='eyes_closed',
                       fps=24, start_frame=10, min_hold_frames=2)
        options.update(kwargs)
        return export_eye_cues(weights, **options)

    def test_threshold_crossings_short_runs_neutral_gap_and_final_interval(self):
        self.assertEqual({'interpolation': 'step', 'keys': [
            {'frame': 10, 'value': 'eyes_open'},
            {'frame': 13, 'value': 'eyes_closed'},
            {'frame': 16, 'value': 'eyes_open'},
            {'frame': 21, 'value': 'eyes_closed'}]},
            self.export([.8, 0, 0, .8, .8, .8, 0, 0, 0, 0, 0, .8, .8, .9]))

    def test_short_closure_is_absorbed_and_end_blink_is_retained(self):
        self.assertEqual({'interpolation': 'step', 'keys': [
            {'frame': 10, 'value': 'eyes_open'},
            {'frame': 16, 'value': 'eyes_closed'}]},
            self.export([0, 0, .9, 0, 0, 0, .8, .8]))

    def test_explicit_asymmetric_drawings_and_validation(self):
        self.assertEqual({'interpolation': 'step', 'keys': [
            {'frame': 0, 'value': 'left_open_right_closed'},
            {'frame': 2, 'value': 'left_closed_right_open'}]},
            self.export([0, 0, 1, 1], open_drawing='left_open_right_closed',
                        closed_drawing='left_closed_right_open', start_frame=0))
        for weights, options in [([0], {}), ([0, float('nan')], {}),
                                 ([0, 1], {'min_hold_frames': 1}),
                                 ([0, 1], {'open_drawing': 'Missing'})]:
            with self.subTest(weights=weights, options=options), self.assertRaises(ValueError):
                self.export(weights, **options)

    def test_idle_samples_feed_production_clip_without_changing_mouth_timing(self):
        # Use actual sampled blink weights from the facial idle rig motion.
        from rig_facial_idle import facial_idle_clip
        from rig_animation import evaluate_track as evaluate_rig_track
        from test_rig_facial_idle import fixture as facial_rig_fixture

        idle = facial_idle_clip(facial_rig_fixture(), duration=.5, fps=24, seed=3,
                                blink_rate_hz=100, reduced_motion=True)
        lid = next(track for track in idle['tracks'] if track['target'] == 'lid.right')
        rig = facial_rig_fixture()
        blink_index = list(rig.geometry.by_id()['lid.right'].morphs).index('blink')
        sampled = [evaluate_rig_track(lid, frame / 24)[blink_index] for frame in range(12)]
        eye_track = self.export(sampled, start_frame=0)

        with tempfile.TemporaryDirectory() as directory:
            bundle = load_project(build_fixture_project(directory))
            clip = copy.deepcopy(bundle['clips']['idle-a@1.0.0'])
            character = bundle['characters']['a@1.0.0']
            eyes = next(component for component in character['components'] if component['id'] == 'eyes')
            for drawing in ('eyes_open', 'eyes_closed'):
                eyes['drawings'][drawing] = copy.deepcopy(eyes['drawings']['default'])
            clip['tracks']['face']['eyes']['drawing'] = eye_track
            validate_clip(clip, bundle['characters'])
            state = [evaluate_clip(clip, frame)['face']['eyes']['drawing'] for frame in range(12)]
            self.assertEqual(12, len(state))
            self.assertEqual('open', evaluate_clip(clip, 4)['mouth']['mouth']['drawing'])
            self.assertEqual('default', evaluate_clip(clip, 8)['mouth']['mouth']['drawing'])
            self.assertEqual('eyes_closed', state[9])
            self.assertEqual('eyes_open', state[11])
