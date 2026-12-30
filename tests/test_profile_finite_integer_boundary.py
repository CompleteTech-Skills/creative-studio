"""Finite integer boundary coverage for profile validation."""
import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from asset_contracts import InputFileError
from profile_spec import parse_profile_bytes, validate_profile


class ProfileFiniteIntegerBoundaryTests(unittest.TestCase):
    def profile(self, max_size_ratio):
        return {
            'schema_version': 1,
            'id': 'tiny-profile',
            'layout': {'columns': 1, 'cell_width': 1, 'cell_height': 1},
            'states': [{
                'id': 'still',
                'frames': 1,
                'durations': [10],
                'purpose': 'boundary test',
                'validation': {'max_size_ratio': max_size_ratio},
            }],
        }

    def test_huge_integers_report_the_usual_field_errors(self):
        field_error = 'invalid profile: still: max_size_ratio must be a finite nonnegative number'
        minimum_error = 'invalid profile: still: max_size_ratio must be at least 1'
        finite_integer = int(sys.float_info.max)

        source = self.profile(finite_integer)
        original = copy.deepcopy(source)
        normalized = validate_profile(source)
        retained = normalized['states'][0]['validation']['max_size_ratio']
        self.assertIs(type(retained), int)
        self.assertEqual(retained, finite_integer)
        self.assertEqual(source, original)

        payload = json.dumps(source).encode('utf-8')
        parsed = parse_profile_bytes(payload)
        parsed_value = parsed['states'][0]['validation']['max_size_ratio']
        self.assertIs(type(parsed_value), int)
        self.assertEqual(parsed_value, finite_integer)

        for value in (2**1024, -(2**1024)):
            with self.subTest(sign='positive' if value > 0 else 'negative'):
                candidate = self.profile(value)
                with self.assertRaises(ValueError) as validation_error:
                    validate_profile(candidate)
                self.assertEqual(str(validation_error.exception), field_error)
                self.assertNotIn(str(abs(value)), str(validation_error.exception))

                overflow_payload = (
                    '{"schema_version":1,"id":"tiny-profile",'
                    '"layout":{"columns":1,"cell_width":1,"cell_height":1},'
                    '"states":[{"id":"still","frames":1,"durations":[10],'
                    '"purpose":"boundary test","validation":{"max_size_ratio":'
                    + str(value) + '}}]}'
                ).encode('ascii')
                with self.assertRaises(InputFileError) as input_error:
                    parse_profile_bytes(overflow_payload)
                self.assertEqual(str(input_error.exception), field_error)
                self.assertNotIn(str(abs(value)), str(input_error.exception))

        below_minimum = self.profile(0.5)
        with self.assertRaises(ValueError) as minimum_validation_error:
            validate_profile(below_minimum)
        self.assertEqual(str(minimum_validation_error.exception), minimum_error)
        with self.assertRaises(InputFileError) as minimum_input_error:
            parse_profile_bytes(json.dumps(below_minimum).encode('utf-8'))
        self.assertEqual(str(minimum_input_error.exception), minimum_error)
