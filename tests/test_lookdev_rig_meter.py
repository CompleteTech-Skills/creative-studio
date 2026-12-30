"""Offline direct-illumination checks against exact lighting-rig registry records."""
import hashlib
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_contracts import Registry, canonical_bytes
from lookdev_rig_meter import meter_rig
from rig_errors import RigError


def common(kind, identifier):
    return dict(schema_version=1, kind=kind, id=identifier, version='1.0.0', dependencies=[],
                provenance=dict(origin='procedural-fixture', tool='lookdev-rig-meter-tests',
                    created_at='2026-10-23T00:00:00Z', source_hashes=[],
                    attribution='Self-authored engineering fixture',
                    license=dict(identifier='CC0-1.0', source='self-authored')),
                validation_status='unvalidated', capabilities=[])


def policy():
    return dict(strict=True, allow_approximations=False, required_features=[], fallback='reject')


def reference(value):
    payload = canonical_bytes(value)
    return dict(id=value['id'], version=value['version'], kind=value['kind'],
                path=value['id'] + '.json', sha256=hashlib.sha256(payload).hexdigest())


def light(identifier, kind, position, intensity, unit, rotation=(0, 0, 0, 1), **extra):
    if kind == 'point':
        extra.setdefault('radius_meters', 0.1)
    return dict(**common('light3d', identifier), type=kind,
                transform=dict(translation_meters=list(position), rotation_xyzw=list(rotation)),
                color=dict(value=[1, 1, 1], encoding='linear-srgb'),
                intensity=dict(value=intensity, unit=unit), casts_shadow=True,
                render_policy=policy(), **extra)


def rig_registry(lights):
    rig = dict(**common('lighting-rig3d', 'meter-rig'), lights=[reference(item) for item in lights],
               render_policy=policy())
    rig['dependencies'] = rig['lights'][:]
    records = lights + [rig]
    return Registry([(item['id'] + '.json', canonical_bytes(item)) for item in records]), reference(rig)


class LookdevRigMeterTests(unittest.TestCase):
    def meter(self, lights, point=(0, 0, 0), normal=(0, 0, 1)):
        registry, rig = rig_registry(lights)
        return meter_rig(registry, rig, point, normal)

    def test_point_inverse_square_and_grazing_incidence(self):
        near = light('near', 'point', (0, 0, 2), 100, 'candela')
        far = light('far', 'point', (0, 0, 4), 100, 'candela')
        near_result, far_result = self.meter([near]), self.meter([far])
        self.assertTrue(near_result['complete'])
        self.assertEqual(near_result['unit'], 'lux')
        self.assertEqual(near_result['contributions'], [{'id': 'near', 'type': 'point', 'lux': 25.0}])
        self.assertAlmostEqual(near_result['total_lux'], 25)
        self.assertAlmostEqual(far_result['total_lux'], 6.25)
        self.assertAlmostEqual(near_result['total_lux'] / far_result['total_lux'], 4)
        self.assertEqual(self.meter([near], normal=(1, 0, 0))['total_lux'], 0)

    def test_directional_lux_is_distance_independent_and_normal_weighted(self):
        first = light('sun-near', 'directional', (0, 0, 1), 300, 'lux')
        distant = light('sun-far', 'directional', (0, 0, 100), 300, 'lux')
        a, b = self.meter([first]), self.meter([distant])
        self.assertAlmostEqual(a['total_lux'], 300)
        self.assertEqual(a['total_lux'], b['total_lux'])
        tilted = self.meter([first], normal=(1, 0, 1))
        self.assertAlmostEqual(tilted['total_lux'], 300 / math.sqrt(2))

    def test_rotated_spot_inner_and_outer_cutoffs(self):
        # A 180-degree Y rotation turns the local -Z spot axis toward world +Z.
        flipped = (0, 1, 0, 0)
        spot = light('spot', 'spot', (0, 0, 0), 100, 'candela', rotation=flipped,
                     spot_inner_radians=0.2, spot_outer_radians=0.5, radius_meters=0.1)
        inside = self.meter([spot], point=(0, 0, 2), normal=(0, 0, -1))['total_lux']
        edge = self.meter([spot], point=(math.sin(0.5) * 2, 0, math.cos(0.5) * 2),
                          normal=(0, 0, -1))['total_lux']
        outside = self.meter([spot], point=(math.sin(0.6) * 2, 0, math.cos(0.6) * 2),
                             normal=(0, 0, -1))['total_lux']
        self.assertAlmostEqual(inside, 25)
        self.assertAlmostEqual(edge, 0, places=7)
        self.assertEqual(outside, 0)

    def test_coincident_point_is_rejected(self):
        lamp = light('coincident', 'point', (0, 0, 0), 10, 'candela')
        with self.assertRaises(ValueError):
            self.meter([lamp])

    def test_wrong_units_and_unsupported_mixed_rig_never_return_partial_total(self):
        wrong = light('wrong', 'point', (0, 0, 2), 100, 'lux')
        with self.assertRaises(RigError):
            self.meter([wrong])
        point = light('valid-point', 'point', (0, 0, 2), 100, 'candela')
        directional = light('valid-sun', 'directional', (0, 0, 0), 10, 'lux')
        area = light('unsupported-area', 'area', (0, 0, 1), 20, 'watt', area_size_meters=[1, 1])
        with self.assertRaises(RigError):
            self.meter([point, directional, area])

    def test_zero_normal_and_invalid_rig_reference_fail_explicitly(self):
        lamp = light('valid-point', 'point', (0, 0, 2), 100, 'candela')
        registry, rig = rig_registry([lamp])
        with self.assertRaises(ValueError):
            meter_rig(registry, rig, (0, 0, 0), (0, 0, 0))
        with self.assertRaises(RigError):
            meter_rig(registry, dict(rig, sha256='0' * 64), (0, 0, 0), (0, 0, 1))


if __name__ == '__main__':
    unittest.main()
