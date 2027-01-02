"""NLA curve and timeline document contracts."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from nla_contracts import schemas, validate_contract
from rig_errors import RigError


def key(frame, value, left=None, right=None, mode='FREE'):
    return dict(frame=frame, value=value,
                handle_left=left or dict(frame=frame - .25, value=value - .25),
                handle_right=right or dict(frame=frame + .25, value=value + .25),
                handle_mode=mode)


def fcurve(keys=None, extrapolation='HOLD'):
    return dict(schema_version=1, kind='nla-fcurve', keys=keys or [key(1, 0.0), key(3, 1.0)],
                extrapolation=extrapolation)


def strip(start, end, **changes):
    result = dict(clip_id='walk', start_frame=start, end_frame=end, scale=1.0, repeat=1.0,
                  blend_in_frames=0.0, blend_out_frames=0.0, blend_mode='REPLACE', influence=1.0,
                  muted=False)
    result.update(changes)
    return result


def timeline(tracks=None):
    return dict(schema_version=1, kind='nla-timeline', tracks=tracks or [
        dict(id='body', strips=[strip(0, 10), strip(10, 20)]),
        dict(id='face', strips=[strip(2, 9, clip_id='smile')]),
    ])


class NlaContractTests(unittest.TestCase):
    def reject(self, doc):
        with self.assertRaises(RigError):
            validate_contract(doc)

    def test_exposes_two_valid_draft_202012_schemas(self):
        available = schemas()
        self.assertEqual(set(available), {'nla-fcurve.schema.json', 'nla-timeline.schema.json'})
        for schema in available.values():
            self.assertEqual(schema['$schema'], 'https://json-schema.org/draft/2020-12/schema')
            Draft202012Validator.check_schema(schema)

    def test_valid_multitrack_and_adjacent_strips_preserve_input(self):
        doc = timeline()
        before = deepcopy(doc)
        self.assertIs(validate_contract(doc), doc)
        self.assertEqual(doc, before)

    def test_strip_limit_applies_per_track(self):
        tracks = []
        for track_index in range(2):
            strips = [strip(frame, frame + 1) for frame in range(3000)]
            tracks.append(dict(id=f'track-{track_index}', strips=strips))
        doc = timeline(tracks)
        self.assertTrue(Draft202012Validator(schemas()['nla-timeline.schema.json']).is_valid(doc))
        self.assertIs(validate_contract(doc), doc)

    def test_fcurve_keys_are_strictly_ordered(self):
        self.reject(fcurve([key(1, 0), key(1, 2)]))
        self.reject(fcurve([key(2, 0), key(1, 2)]))

    def test_finite_handle_coordinates_and_supported_modes(self):
        bad = fcurve()
        bad['keys'][0]['handle_left']['frame'] = float('inf')
        self.reject(bad)
        for mode in ('AUTO_CLAMPED', 'VECTOR', 'FREE', 'ALIGNED'):
            validate_contract(fcurve([key(0, 0, mode=mode), key(1, 1, mode=mode)]))
        self.reject(fcurve([key(0, 0, mode='AUTO'), key(1, 1)]))
        for mode in ('HOLD', 'CYCLE', 'CYCLE_OFFSET', 'PING_PONG'):
            validate_contract(fcurve(extrapolation=mode))
        self.reject(fcurve(extrapolation='LINEAR'))

    def test_overlapping_active_strips_conflict_on_same_track_only(self):
        validate_contract(timeline([dict(id='a', strips=[strip(0, 10), strip(10, 20)]),
                                    dict(id='b', strips=[strip(0, 10, clip_id='other')])]))
        self.reject(timeline([dict(id='a', strips=[strip(0, 10), strip(9, 20, influence=.5)])]))
        # Muted overlap is not active and independent tracks may overlap freely.
        validate_contract(timeline([dict(id='a', strips=[strip(0, 10), strip(9, 20, muted=True)]),
                                    dict(id='b', strips=[strip(0, 10)])]))

    def test_scale_repeat_range_blends_and_influence(self):
        for field, value in (('scale', 0), ('scale', -1), ('repeat', 0), ('repeat', -1),
                             ('start_frame', -1), ('end_frame', 0), ('blend_in_frames', -1),
                             ('blend_out_frames', 12), ('influence', -0.1), ('influence', 1.1)):
            doc = timeline([dict(id='a', strips=[strip(0, 10)])])
            doc['tracks'][0]['strips'][0][field] = value
            with self.subTest(field=field, value=value):
                self.reject(doc)

    def test_unknown_blend_mode_rejected(self):
        self.reject(timeline([dict(id='a', strips=[strip(0, 10, blend_mode='SCREEN')])]))

    def test_record_bounds_are_enforced(self):
        # The module publishes its limit so callers can inspect the same resource bound.
        from nla_contracts import MAX_RECORDS
        doc = fcurve([key(i, 0.0) for i in range(MAX_RECORDS + 1)])
        self.reject(doc)

    def test_cli_capabilities_and_validate_exit_status(self):
        script = ROOT / 'scripts/nla_animation.py'
        good = timeline()
        bad = timeline([dict(id='a', strips=[strip(0, 10, scale=0)])])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'timeline.json'
            path.write_text(json.dumps(good), encoding='utf-8')
            result = subprocess.run([sys.executable, str(script), 'validate', '--file', str(path)],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(json.loads(result.stdout)['valid'])
            path.write_text(json.dumps(bad), encoding='utf-8')
            result = subprocess.run([sys.executable, str(script), 'validate', '--file', str(path)],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn('error', json.loads(result.stderr))
        result = subprocess.run([sys.executable, str(script), 'capabilities'], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(json.loads(result.stdout)['contracts'])


if __name__ == '__main__':
    unittest.main()
