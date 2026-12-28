import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


class BenchmarkTests(unittest.TestCase):
    def test_statistics(self):
        from benchmark_studio import summarize
        result = summarize([4.0, 1.0, 3.0, 2.0], [10, 50, 20, 30])
        self.assertEqual(result['median_seconds'], 2.5)
        self.assertEqual(result['p95_seconds'], 4.0)
        self.assertEqual(result['peak_bytes'], 50)
        self.assertEqual(result['samples'], 4)
        with self.assertRaises(ValueError):
            summarize([], [])

    def test_fixture_composes_and_validates(self):
        from benchmark_studio import atlas_fixture, mesh_fixture, validate
        from compose_atlas import compose_from_source_atlas
        from model3d_topology import topology_report
        from profile_spec import load_profile, row_specs
        with tempfile.TemporaryDirectory() as tmp:
            source, composed = Path(tmp) / 'source.png', Path(tmp) / 'composed.png'
            atlas_fixture(source)
            image = compose_from_source_atlas(source, False)
            profile = load_profile()
            layout = profile['layout']
            for _, row, count in row_specs(profile):
                for column in range(layout['columns']):
                    x, y = column * layout['cell_width'] + 25, row * layout['cell_height'] + 25
                    self.assertEqual(image.getpixel((x, y))[3] != 0, column < count)
            image.save(composed)
            validate(composed)
        topology = topology_report(mesh_fixture(4))
        self.assertEqual(topology['triangles'], 32)
        self.assertEqual(topology['degenerate_faces'], [])
        self.assertEqual(topology['nonmanifold_edges'], [])
        self.assertEqual(len(topology['face_components']), 1)

    def test_validation_failure_is_an_error(self):
        from benchmark_studio import validate
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'empty.png'
            Image.new('RGBA', (10, 10)).save(path)
            with self.assertRaises(RuntimeError):
                validate(path)

    def test_quick_runs_real_operations_without_paths(self):
        from benchmark_studio import mesh_fixture
        self.assertEqual(len(mesh_fixture(100).triangles), 20000)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'report.json'
            subprocess.run([sys.executable, str(ROOT / 'scripts/benchmark_studio.py'),
                            '--quick', '--output', str(output)], check=True,
                           capture_output=True, text=True)
            raw = output.read_text(encoding='utf-8')
            data = json.loads(raw)
            self.assertNotIn(str(ROOT), raw)
            self.assertNotIn(tmp, raw)
            self.assertEqual(set(data['operations']), {'compose_atlas', 'validate_atlas', 'topology_report'})
            self.assertTrue(data['quick'])
            self.assertGreater(data['fixture']['triangles'], 0)
            for metric in data['operations'].values():
                self.assertGreater(metric['median_seconds'], 0)
                self.assertGreaterEqual(metric['p95_seconds'], metric['median_seconds'])
                self.assertGreater(metric['peak_bytes'], 0)
                self.assertGreater(metric['samples'], 0)


if __name__ == '__main__':
    unittest.main()
