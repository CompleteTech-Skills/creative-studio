"""Offline acceptance evidence for the Geometry Nodes staircase example."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from geonodes_contracts import validate_graph


class GeonodesStaircaseAcceptanceTests(unittest.TestCase):
    def run_demo(self, destination, *options, expected=0):
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / 'demonstrate_geonodes.py'),
             '--destination', str(destination), *options],
            cwd=REPO, text=True, capture_output=True, check=False,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def load_artifacts(self, destination):
        graph_path = destination / 'graph.json'
        reference_path = destination / 'references.json'
        manifest_path = destination / 'manifest.json'
        graph = json.loads(graph_path.read_text(encoding='utf-8'))
        references = json.loads(reference_path.read_text(encoding='utf-8'))
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        return graph, references, manifest, {
            'graph.json': graph_path,
            'references.json': reference_path,
        }

    def test_outdoor_staircase_graph_references_and_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'demo'
            self.run_demo(destination)
            graph, references, manifest, paths = self.load_artifacts(destination)

            self.assertEqual(validate_graph(graph), graph)
            self.assertEqual(graph['kind'], 'geonodes-graph')
            self.assertEqual(manifest['parameters']['scenario'], 'outdoor-staircase')
            self.assertEqual(manifest['units'], {'length': 'm', 'angle': 'rad'})
            self.assertIn('offline', manifest['scope'].lower())
            self.assertEqual(set(manifest['artifacts']), {'graph.json', 'references.json'})
            for name, path in paths.items():
                self.assertEqual(manifest['artifacts'][name]['sha256'],
                                 hashlib.sha256(path.read_bytes()).hexdigest())

            # Keep executable graph data separate from numerical references.
            self.assertNotIn('references', graph)
            self.assertNotIn('samples', graph)
            self.assertEqual(references['kind'], 'geonodes-numerical-references')
            self.assertEqual(references['scenario'], 'outdoor-staircase')
            self.assertEqual(references['units']['length'], 'm')

            steps = references['staircase']['treads']
            self.assertGreaterEqual(len(steps), 3)
            rise = references['staircase']['riser_height']
            run = references['staircase']['tread_depth']
            for index, tread in enumerate(steps):
                self.assertAlmostEqual(tread['rise'], rise, places=12)
                self.assertAlmostEqual(tread['run'], run, places=12)
                self.assertAlmostEqual(tread['elevation'], (index + 1) * rise, places=12)

            cable = references['cable']
            points = cable['samples']
            self.assertGreaterEqual(len(points), 3)
            self.assertEqual(points[0], cable['start'])
            self.assertEqual(points[-1], cable['end'])
            self.assertLess(points[len(points) // 2][1], points[0][1])
            self.assertAlmostEqual(points[0][1] - min(point[1] for point in points),
                                   cable['sag'], places=9)

            placements = references['placements']
            self.assertEqual(placements['seed'], manifest['parameters']['seed'])
            self.assertGreaterEqual(len(placements['items']), 3)
            spacing = placements['minimum_spacing']
            for index, first in enumerate(placements['items']):
                for second in placements['items'][index + 1:]:
                    dx = first['position'][0] - second['position'][0]
                    dz = first['position'][2] - second['position'][2]
                    self.assertGreaterEqual((dx * dx + dz * dz) ** 0.5 + 1e-12, spacing)
            self.assertEqual(placements['items'], references['repeatability_check'])

            prohibited = ('fake mesh', 'baked attribute', 'blender executed',
                          'khronos passed', 'rendered frame')
            text = json.dumps([graph, references, manifest]).lower()
            for phrase in prohibited:
                self.assertNotIn(phrase, text)

    def test_parameter_change_changes_graph_and_manifest_and_destination_is_exclusive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, changed = root / 'first', root / 'changed'
            self.run_demo(first)
            self.run_demo(changed, '--riser-height', '0.21')
            first_graph, first_refs, first_manifest, _ = self.load_artifacts(first)
            changed_graph, changed_refs, changed_manifest, _ = self.load_artifacts(changed)
            self.assertNotEqual(first_graph, changed_graph)
            self.assertNotEqual(first_refs['staircase'], changed_refs['staircase'])
            self.assertNotEqual(first_manifest['parameters'], changed_manifest['parameters'])

            before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in first.iterdir() if path.is_file()}
            result = self.run_demo(first, expected=2)
            self.assertIn('exists', (result.stdout + result.stderr).lower())
            after = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in first.iterdir() if path.is_file()}
            self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
