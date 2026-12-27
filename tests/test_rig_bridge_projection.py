import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bridge_2d3d_contracts import validate_request, validate_receipt, schemas
from profile_spec import validate_profile
from asset_contracts import hash_object
from jsonschema import Draft202012Validator


class ProjectionContracts(unittest.TestCase):
    def setUp(self):
        self.profile = validate_profile({'schema_version': 1, 'id': 'demo',
            'layout': {'columns': 3, 'cell_width': 192, 'cell_height': 208},
            'states': [{'id': 'idle', 'frames': 2, 'durations': [100, 200], 'purpose': 'rest'},
                       {'id': 'jump', 'frames': 3, 'durations': [50, 75, 100], 'purpose': 'jump'}]})
        self.request = {'schema_version': 1, 'kind': 'bridge-3d-to-2d-spec',
            'source': {'kind': 'RigAsset', 'sha256': 'a'*64, 'derived_from_3d': True},
            'profile_sha256': hash_object(self.profile),
            'clips': {'idle': 'rest', 'jump': 'leap'},
            'camera': {'azimuth_degrees': 45, 'elevation_degrees': 15},
            'margin': 0.1, 'supersample': 2, 'resampling': 'lanczos'}
        self.receipt = {'schema_version': 1, 'kind': 'bridge-sprite-sheet-receipt',
            'request_sha256': hash_object(self.request), 'source': copy.deepcopy(self.request['source']),
            'view_matrix': [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
            'viewport': [0, 0, 192, 208], 'rows': []}
        for state in self.profile['states']:
            t = 0
            frames = []
            for i, duration in enumerate(state['durations']):
                frames.append({'index': i, 'time_ms': t,
                    'sha256': hashlib.sha256((state['id'] + str(i)).encode()).hexdigest()})
                t += duration
            self.receipt['rows'].append({'state': state['id'], 'clip': self.request['clips'][state['id']], 'frames': frames})

    def test_valid(self):
        for name, schema in schemas().items():
            Draft202012Validator.check_schema(schema)
            Draft202012Validator(schema).validate(self.request if name == 'bridge-3d-to-2d-spec' else self.receipt)
        validate_request(self.request, self.profile, {'rest', 'leap'})
        validate_receipt(self.receipt, self.request, self.profile, {'rest', 'leap'})

    def test_upstream_state_and_clip_identifiers(self):
        state_id = 'a' * 129
        clip_id = 'clip:contact_orientation'
        self.profile['states'][0]['id'] = state_id
        self.profile['export']['static_state'] = state_id
        self.request['profile_sha256'] = hash_object(self.profile)
        del self.request['clips']['idle']
        self.request['clips'][state_id] = clip_id
        self.receipt['request_sha256'] = hash_object(self.request)
        self.receipt['rows'][0]['state'] = state_id
        self.receipt['rows'][0]['clip'] = clip_id
        validate_request(self.request, self.profile, {clip_id, 'leap'})
        validate_receipt(self.receipt, self.request, self.profile, {clip_id, 'leap'})

    def test_missing_clip(self):
        with self.assertRaises(ValueError): validate_request(self.request, self.profile, {'rest'})
        del self.request['clips']['jump']
        with self.assertRaises(ValueError): validate_request(self.request, self.profile, {'rest', 'leap'})

    def test_duplicate_frame(self):
        self.receipt['rows'][0]['frames'][1]['index'] = 0
        with self.assertRaises(ValueError): validate_receipt(self.receipt, self.request, self.profile, {'rest', 'leap'})

    def test_bad_matrix(self):
        self.receipt['view_matrix'][2] = [0, 0, 0, 0]
        with self.assertRaises(ValueError): validate_receipt(self.receipt, self.request, self.profile, {'rest', 'leap'})
        self.receipt['view_matrix'] = [[1, 0, 0, 2097152], [0, 1, 0, 0],
                                       [0, 0, 1, 0], [1 / 2097152, 0, 0, 1]]
        with self.assertRaises(ValueError): validate_receipt(self.receipt, self.request, self.profile, {'rest', 'leap'})

    def test_other_source(self):
        self.receipt['source']['sha256'] = 'b'*64
        with self.assertRaises(ValueError): validate_receipt(self.receipt, self.request, self.profile, {'rest', 'leap'})

    def test_timing_viewport_and_hash(self):
        for mutation in ('time_ms', 'viewport', 'sha256'):
            with self.subTest(mutation=mutation):
                receipt = copy.deepcopy(self.receipt)
                if mutation == 'viewport': receipt['viewport'] = [0, 0, 191, 208]
                elif mutation == 'sha256': receipt['rows'][0]['frames'][0]['sha256'] = 'bad'
                else: receipt['rows'][0]['frames'][1]['time_ms'] += 1
                with self.assertRaises(ValueError): validate_receipt(receipt, self.request, self.profile, {'rest', 'leap'})

    def test_request_constraints(self):
        for key, value in [('margin', -0.1), ('supersample', 5), ('resampling', 'unknown'),
                           ('camera', {'azimuth_degrees': 361, 'elevation_degrees': 0})]:
            with self.subTest(key=key):
                request = copy.deepcopy(self.request); request[key] = value
                with self.assertRaises(ValueError): validate_request(request, self.profile, {'rest', 'leap'})

if __name__ == '__main__': unittest.main()
