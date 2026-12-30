"""Offline Blender cloth job payloads preserve the sewing mesh contracts."""
import json
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
from cloth_pattern_contracts import validate_contract
from cloth_pattern_mesh import mesh_pattern
from test_cloth_pattern_contracts import panel, pattern, seam, cotton
from cloth_blender_drape import build_job


def two_panels():
    a = panel('front', [[0, 0], [1, 0], [1, 1], [0, 1]])
    b = panel('back', [[0, 0], [1, 0], [1, 1], [0, 1]])
    a['triangle_target_edge_m'] = b['triangle_target_edge_m'] = 0.2
    b['placement']['rotation'] = [0, 1, 0, 0]
    value = pattern(a, b, seams=[seam('side', 'front', 1, 'back', 3, flip=True)])
    validate_contract(value)
    return value


class ClothBlenderDrapeTests(unittest.TestCase):
    def test_import_and_build_are_bpy_independent(self):
        self.assertNotIn('bpy', sys.modules)
        payload = build_job(two_panels(), {'main': cotton()})
        self.assertEqual(payload['kind'], 'cloth-sewing-job')

    def test_oriented_panels_reversed_seam_and_unique_loose_edges(self):
        spec = two_panels()
        mesh = mesh_pattern(spec)
        payload = build_job(spec, {'main': cotton()})
        self.assertEqual(payload['panel_ranges']['front']['count'], mesh['panels']['front']['count'])
        self.assertEqual(payload['panel_ranges']['back']['count'], mesh['panels']['back']['count'])
        self.assertTrue(payload['faces'])
        self.assertEqual(len(payload['vertices']), len(payload['uvs']))
        face_edges = {tuple(sorted((face[i], face[(i + 1) % len(face)])))
                      for face in payload['faces'] for i in range(len(face))}
        sewing_edges = [tuple(sorted(edge)) for edge in payload['sewing_edges']]
        self.assertEqual(len(sewing_edges), len(set(sewing_edges)))
        self.assertTrue(all(edge not in face_edges for edge in sewing_edges))
        self.assertGreater(len(sewing_edges), 0)

    def test_repeated_endpoints_do_not_duplicate_springs(self):
        spec = two_panels()
        mesh = mesh_pattern(spec)
        payload = build_job(spec, {'main': cotton()})
        keys = [tuple(sorted(edge)) for edge in payload['sewing_edges']]
        self.assertEqual(len(keys), len(set(keys)))
        # Every sampled stitch point is retained once, including shared edge corners.
        self.assertEqual(len(keys), len(mesh['stitch_pairs']))

    def test_pins_must_name_existing_local_vertices_and_finite_weights(self):
        spec = two_panels()
        valid = build_job(spec, {'main': cotton()}, pins={'front': {0: 1.0, 1: 0.25}})
        self.assertTrue(valid['pin_weights'])
        for pins in ({'ghost': {0: 1.0}}, {'front': {-1: 1.0}}, {'front': {10**9: 1.0}},
                     {'front': {0: -0.1}}, {'front': {0: 1.1}}, {'front': {0: float('nan')}}):
            with self.subTest(pins=pins), self.assertRaises(ValueError):
                build_job(spec, {'main': cotton()}, pins=pins)

    def test_numeric_limits_and_impossible_sewing_pairs_are_rejected(self):
        spec = two_panels()
        with self.assertRaises(ValueError):
            build_job(spec, {'main': cotton()}, warmup_frames=-1)
        with self.assertRaises(ValueError):
            build_job(spec, {'main': cotton()}, warmup_frames=10**9)
        with self.assertRaises(ValueError):
            build_job(spec, {'main': cotton()}, max_vertices=1)
        with self.assertRaises(ValueError):
            build_job(spec, {'main': cotton()}, max_triangles=1)
        single = panel('single', [[0, 0], [1, 0], [1, 1], [0, 1]])
        single['triangle_target_edge_m'] = 0.2
        collapsed = pattern(single, seams=[seam('fold', 'single', 0, 'single', 1, flip=True)])
        with self.assertRaises(ValueError):
            build_job(collapsed, {'main': cotton()})

    def test_json_round_trip_is_deterministic(self):
        first = build_job(two_panels(), {'main': cotton()}, pins={'front': {0: 1.0}})
        encoded = json.dumps(first, sort_keys=True, separators=(',', ':'), allow_nan=False)
        second = build_job(two_panels(), {'main': cotton()}, pins={'front': {0: 1.0}})
        self.assertEqual(encoded, json.dumps(second, sort_keys=True, separators=(',', ':'), allow_nan=False))
        self.assertEqual(first, json.loads(encoded))


if __name__ == '__main__':
    unittest.main()
