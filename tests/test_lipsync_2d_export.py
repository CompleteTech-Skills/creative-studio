"""Frame-exact conversion and production contract integration."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_lipsync_2d_export import export_mouth_cues
from production_contracts import load_project, validate_shot
from production_fixture import build_fixture_project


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
