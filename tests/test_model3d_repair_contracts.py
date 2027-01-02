"""Bounded mesh-repair contract tests; no geometry operators are executed."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rig_errors import RigError
from mesh_repair_contracts import schemas, validate_report, validate_spec


def ref(root, name='mesh.bin'):
    data = (root / name).read_bytes()
    return dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def spec(root):
    return dict(schema_version=1, kind='mesh-repair-spec', mesh=ref(root),
                budgets=dict(max_vertices=100_000, max_triangles=200_000,
                             max_voxels=1_000_000),
                tolerances=dict(position=0.001, angle_degrees=35.0),
                operations=[dict(type='fill_holes', max_hole_edges=32),
                            dict(type='decimate_preserve_uv', target_ratio=0.5,
                                 uv_seam_pins=True, crease_angle_degrees=35.0),
                            dict(type='voxel_remesh', voxel_size=0.1,
                                 grid_dimensions=[10, 20, 30])])


def report(root):
    counts = dict(open_boundary_loops=1, nonmanifold_edges=0, pinch_vertices=0,
                  degenerate_slivers=0, euler_characteristic=2)
    return dict(schema_version=1, kind='mesh-repair-report', mesh=ref(root),
                pre=dict(counts), post=dict(counts, open_boundary_loops=0),
                volume_delta=0.002)


class MeshRepairContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'mesh.bin').write_bytes(b'authorized synthetic mesh bytes')

    def assertCode(self, code, callback):
        with self.assertRaises(RigError) as caught:
            callback()
        self.assertEqual(caught.exception.report['code'], code)

    def test_schema_discovery_and_valid_spec_and_report(self):
        definitions = schemas()
        self.assertEqual(set(definitions), {'mesh-repair-spec.schema.json',
                                            'mesh-repair-report.schema.json'})
        self.assertTrue(all(item['$schema'].endswith('2020-12/schema')
                            for item in definitions.values()))
        self.assertEqual(validate_spec(spec(self.root), root=self.root), spec(self.root))
        self.assertEqual(validate_report(report(self.root), root=self.root), report(self.root))

    def test_voxel_grid_product_is_checked_before_work(self):
        value = spec(self.root)
        value['budgets']['max_voxels'] = 500
        value['operations'][-1]['grid_dimensions'] = [100, 100, 100]
        self.assertCode('MESH_REPAIR_BUDGET',
                        lambda: validate_spec(value, root=self.root, verify_bytes=False))

    def test_invalid_tolerance_and_contradictory_operations_are_rejected(self):
        value = spec(self.root)
        value['tolerances']['position'] = -0.01
        self.assertCode('MESH_REPAIR_SCHEMA', lambda: validate_spec(value, root=self.root))
        value = spec(self.root)
        value['operations'] = [dict(type='voxel_remesh', voxel_size=0.1,
                                    grid_dimensions=[10, 10, 10]),
                               dict(type='fill_holes', max_hole_edges=8)]
        with self.assertRaises(RigError) as caught:
            validate_spec(value, root=self.root, verify_bytes=False)
        self.assertIn('operations', str(caught.exception.report).lower())

    def test_malformed_report_metrics_are_field_specific(self):
        value = report(self.root)
        value['pre']['nonmanifold_edges'] = -1
        with self.assertRaises(RigError) as caught:
            validate_report(value, root=self.root, verify_bytes=False)
        self.assertIn('nonmanifold_edges', str(caught.exception.report))

    def test_structural_reference_validation_and_changed_bytes(self):
        value = spec(self.root)
        validate_spec(value, root=self.root, verify_bytes=False)
        (self.root / 'mesh.bin').write_bytes(b'changed payload bytes')
        self.assertCode('MESH_REPAIR_REFERENCE', lambda: validate_spec(value, root=self.root))

    def test_cli_validates_referenced_file(self):
        path = self.root / 'spec.json'
        path.write_text(json.dumps(spec(self.root)), encoding='utf-8')
        run = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'mesh_repair.py'),
                              'validate', '--file', str(path)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('mesh-repair-spec', run.stdout)


if __name__ == '__main__':
    unittest.main()
