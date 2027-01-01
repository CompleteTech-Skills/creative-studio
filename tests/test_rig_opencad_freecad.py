import hashlib
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from opencad_freecad import inspect, prepare_export_request, validate_inspection_bytes


class FreeCADInspectionProtocolTests(unittest.TestCase):
    def setUp(self):
        self.source = b'fixture FCStd bytes, not a native document'
        self.digest = hashlib.sha256(self.source).hexdigest()

    def response(self, **updates):
        value = {
            'protocol_version': 1,
            'source_sha256': self.digest,
            'tool': {'name': 'FreeCAD', 'version': '0.21'},
            'objects': [
                {'id': 'assembly', 'type': 'App::Part', 'parent_id': None},
                {'id': 'body', 'type': 'PartDesign::Body', 'parent_id': 'assembly'},
                {'id': 'solid', 'type': 'Part::Feature', 'parent_id': 'body'},
            ],
            'parameters': [
                {'scope': 'body', 'name': 'Width', 'value': 12.5, 'source_type': 'VarSet'},
                {'scope': 'body', 'name': 'Height', 'value': 4, 'source_type': 'Spreadsheet'},
            ],
        }
        value.update(updates)
        return value

    def encoded(self, value=None):
        return json.dumps(value or self.response(), separators=(',', ':')).encode('utf-8')

    def test_nested_supported_objects_and_declared_parameters_round_trip(self):
        result = validate_inspection_bytes(self.encoded(), self.digest)
        self.assertEqual([item['id'] for item in result['objects']], ['assembly', 'body', 'solid'])
        self.assertEqual(result['objects'][2]['parent_id'], 'body')
        self.assertEqual({item['source_type'] for item in result['parameters']}, {'VarSet', 'Spreadsheet'})

    def test_duplicate_json_keys_are_rejected_at_byte_boundary(self):
        raw = (b'{"protocol_version":1,"protocol_version":1,'
               b'"source_sha256":"' + self.digest.encode() + b'"}')
        with self.assertRaises(RigError):
            validate_inspection_bytes(raw, self.digest)

    def test_source_identity_must_match_captured_digest(self):
        with self.assertRaises(RigError):
            validate_inspection_bytes(self.encoded({'source_sha256': '0' * 64}), self.digest)

    def test_dangling_parent_is_rejected(self):
        value = self.response()
        value['objects'][2]['parent_id'] = 'missing'
        with self.assertRaises(RigError):
            validate_inspection_bytes(self.encoded(value), self.digest)

    def test_duplicate_object_ids_are_rejected(self):
        value = self.response()
        value['objects'].append({'id': 'body', 'type': 'PartDesign::Body', 'parent_id': 'assembly'})
        with self.assertRaises(RigError):
            validate_inspection_bytes(self.encoded(value), self.digest)

    def test_cyclic_parent_hierarchy_is_rejected(self):
        value = self.response()
        value['objects'][0]['parent_id'] = 'solid'
        with self.assertRaises(RigError):
            validate_inspection_bytes(self.encoded(value), self.digest)

    def test_unsupported_object_type_is_rejected(self):
        value = self.response()
        value['objects'][1]['type'] = 'App::FeaturePython'
        with self.assertRaises(RigError):
            validate_inspection_bytes(self.encoded(value), self.digest)

    def test_reply_size_is_bounded_before_json_decode(self):
        with self.assertRaises(RigError):
            validate_inspection_bytes(b' ' * (1024 * 1024 + 1), self.digest)

    def test_ambiguous_parameter_alias_is_rejected_for_override(self):
        value = self.response()
        value['objects'].append({'id': 'other', 'type': 'PartDesign::Body', 'parent_id': 'assembly'})
        value['parameters'].append({'scope': 'other', 'name': 'Width', 'value': 7, 'source_type': 'VarSet'})
        with self.assertRaises(RigError):
            validate_inspection_bytes(self.encoded(value), self.digest, overrides={'Width': 8})

    def test_scoped_alias_disambiguates_override_but_bare_alias_does_not(self):
        value = self.response()
        value['objects'].append({'id': 'other', 'type': 'PartDesign::Body', 'parent_id': 'assembly'})
        value['parameters'].append({'scope': 'other', 'name': 'Width', 'value': 7, 'source_type': 'VarSet'})
        result = validate_inspection_bytes(
            self.encoded(value), self.digest, overrides={'body.Width': 8})
        self.assertEqual(result['source_sha256'], self.digest)
        with self.assertRaises(RigError):
            validate_inspection_bytes(self.encoded(value), self.digest, overrides={'Width': 8})

    def test_undeclared_parameter_override_is_rejected(self):
        with self.assertRaises(RigError):
            validate_inspection_bytes(self.encoded(), self.digest, overrides={'Depth': 9})

    def test_nonfinite_override_is_rejected(self):
        for value in (float('nan'), float('inf'), True):
            with self.subTest(value=value), self.assertRaises(RigError):
                validate_inspection_bytes(self.encoded(), self.digest, overrides={'Width': value})

    def test_export_request_is_data_only_and_keeps_validated_source_identity(self):
        request = prepare_export_request(self.response(), {'Width': 8})
        self.assertEqual(request, {'protocol_version': 1, 'source_sha256': self.digest,
                                   'overrides': {'Width': 8}})
        with self.assertRaises(RigError):
            prepare_export_request(self.response(), {'Depth': 8})

    def test_missing_freecad_command_is_structured(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'part.FCStd'
            path.write_bytes(self.source)
            with patch('opencad_freecad.find_freecadcmd', return_value=None):
                with self.assertRaises(RigError) as caught:
                    inspect(path)
        self.assertEqual(caught.exception.code, 'OPENCAD_FREECAD_MISSING')


if __name__ == '__main__':
    unittest.main()
