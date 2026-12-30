"""Read-only fractional sampling of verified native rigid animation exports."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import physics_subframes as subframes

EXPORT = Path(__file__).resolve().parent / 'results/physics-backends-20261024/pybullet-demo/animation'


class PhysicsSubframeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.export = Path(self.temp.name) / 'animation'
        shutil.copytree(EXPORT, self.export)

    def sample(self, value, **kwargs):
        return subframes.sample_export(self.export, value, **kwargs)

    def rewrite(self, mutate, *, update_hash=True):
        path = self.export / 'transforms.json'
        value = json.loads(path.read_bytes())
        mutate(value)
        data = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
        path.write_bytes(data)
        manifest_path = self.export / 'export.json'
        manifest = json.loads(manifest_path.read_bytes())
        if update_hash:
            manifest['sha256'] = hashlib.sha256(data).hexdigest()
            manifest['bytes'] = len(data)
        manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(',', ':')))

    def test_exact_sample_preserves_native_identity_and_provenance(self):
        result = self.sample(Fraction(8, 24))
        self.assertEqual(result['source'], 'stored-exact-sample')
        self.assertEqual(result['bracket_frames'], [8, 8])
        self.assertEqual(result['weight'], {'numerator': 0, 'denominator': 1})
        self.assertEqual(result['time'], {'numerator': 1, 'denominator': 3})
        self.assertEqual(result['world_sha256'], json.loads((self.export / 'export.json').read_text())['world_sha256'])
        self.assertTrue(result['fixture'])
        self.assertEqual(result['review_status'], 'unreviewed')
        self.assertEqual([body['id'] for body in result['bodies']], ['ball', 'floor'])
        self.assertEqual(result['bodies'][0], json.loads((self.export / 'transforms.json').read_text())['samples'][8]['bodies'][0])

    def test_fractional_preview_requires_opt_in_and_reports_bracket(self):
        query = Fraction(17, 48)  # half way between native frames 8 and 9 at 24 fps
        with self.assertRaisesRegex(ValueError, 'allow_derived'):
            self.sample(query)
        result = self.sample(query, allow_derived=True)
        self.assertEqual(result['source'], 'derived-preview-interpolation')
        self.assertEqual(result['bracket_frames'], [8, 9])
        self.assertEqual(result['weight'], {'numerator': 1, 'denominator': 2})
        self.assertAlmostEqual(result['bodies'][0]['translation'][1],
                               (json.loads((self.export / 'transforms.json').read_text())['samples'][8]['bodies'][0]['translation'][1] +
                                json.loads((self.export / 'transforms.json').read_text())['samples'][9]['bodies'][0]['translation'][1]) / 2)

    def test_queries_are_independent_and_exact_endpoints_are_preserved(self):
        later = self.sample(Fraction(20, 24), allow_derived=True)
        earlier = self.sample(Fraction(1, 48), allow_derived=True)
        self.assertEqual(later['bracket_frames'], [20, 20])
        self.assertEqual(earlier['bracket_frames'], [0, 1])
        self.assertEqual(earlier['weight'], {'numerator': 1, 'denominator': 2})
        self.assertEqual(self.sample(Fraction(0))['bracket_frames'], [0, 0])
        self.assertEqual(self.sample(Fraction(48, 24))['bracket_frames'], [48, 48])

    def test_nonsequential_queries_remain_local_across_cut_boundary(self):
        # A cut is a consumer boundary; it must not reset or carry sampler state.
        first = self.sample(Fraction(25, 48), allow_derived=True)
        second = self.sample(Fraction(23, 48), allow_derived=True)
        again = self.sample(Fraction(25, 48), allow_derived=True)
        self.assertEqual(first['bracket_frames'], [12, 13])
        self.assertEqual(second['bracket_frames'], [11, 12])
        self.assertEqual(first, again)

    def test_shortest_arc_treats_equivalent_quaternion_signs_as_same_rotation(self):
        def signs(value):
            value['samples'][9]['bodies'][0]['rotation'] = [0, 0, 0, -1]
        self.rewrite(signs)
        result = self.sample(Fraction(17, 48), allow_derived=True)
        self.assertAlmostEqual(abs(result['bodies'][0]['rotation'][3]), 1.0)
        self.assertAlmostEqual(sum(x*x for x in result['bodies'][0]['rotation']), 1.0)

    def test_fractional_rate_time_uses_exact_rational_clock(self):
        self.rewrite(lambda value: value.update(fps={'numerator': 30000, 'denominator': 1001}))
        result = self.sample(Fraction(1001, 60000), allow_derived=True)
        self.assertEqual(result['bracket_frames'], [0, 1])
        self.assertEqual(result['weight'], {'numerator': 1, 'denominator': 2})

    def test_missing_body_and_malformed_grid_are_rejected(self):
        self.rewrite(lambda value: value['samples'][4]['bodies'].pop())
        with self.assertRaisesRegex(ValueError, 'body'):
            self.sample(Fraction(7, 48), allow_derived=True)

        self.export = Path(self.temp.name) / 'malformed'
        shutil.copytree(EXPORT, self.export)
        self.rewrite(lambda value: value['samples'][4].update(frame=3))
        with self.assertRaisesRegex(ValueError, 'frame|grid|sample'):
            self.sample(Fraction(7, 48), allow_derived=True)

    def test_payload_hash_mismatch_and_out_of_range_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'range|outside|bounds'):
            self.sample(Fraction(-1, 24), allow_derived=True)
        self.rewrite(lambda value: value['samples'][0]['bodies'][0]['translation'].__setitem__(0, 99), update_hash=False)
        with self.assertRaisesRegex(ValueError, 'hash|digest|verified'):
            self.sample(Fraction(0))


if __name__ == '__main__':
    unittest.main()
