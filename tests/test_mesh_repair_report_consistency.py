"""Consistency checks between a mesh-repair report and its verified spec file.

These tests verify contract consistency and bounded byte verification only;
they do not execute repair operators or measure mesh geometry bytes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import mesh_repair_contracts as mrc
from rig_errors import RigError


def _write_ref(root: Path, name: str, data: bytes) -> dict:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def _write_json_ref(root: Path, name: str, payload: object) -> dict:
    return _write_ref(root, name, json.dumps(payload).encode('utf-8'))


def _spec(mesh_ref: dict, *, max_vertices: int = 8, max_triangles: int = 12,
          max_voxels: int = 1_000, operations: list[dict] | None = None) -> dict:
    if operations is None:
        operations = [
            dict(type='fill_holes', max_hole_edges=32),
            dict(type='voxel_remesh', voxel_size=0.1, grid_dimensions=[2, 2, 2]),
        ]
    return dict(
        schema_version=1,
        kind='mesh-repair-spec',
        mesh=mesh_ref,
        budgets=dict(max_vertices=max_vertices, max_triangles=max_triangles,
                     max_voxels=max_voxels),
        tolerances=dict(position=0.001, angle_degrees=35.0),
        operations=operations,
    )


def _metrics(*, vertices: int | None = 8, triangles: int | None = 12,
             open_boundary_loops: int = 0) -> dict:
    value = dict(
        open_boundary_loops=open_boundary_loops,
        nonmanifold_edges=0,
        pinch_vertices=0,
        degenerate_slivers=0,
        euler_characteristic=2,
    )
    if vertices is not None:
        value['vertices'] = vertices
    else:
        value['vertices'] = None
    if triangles is not None:
        value['triangles'] = triangles
    else:
        value['triangles'] = None
    return value


def _report(mesh_ref: dict, spec_ref: dict | None, *,
            status: str = 'completed',
            operations: list[dict] | None = None,
            pre: dict | None = None,
            post: dict | None = None,
            volume_delta: float | None = 0.0) -> dict:
    doc = dict(
        schema_version=1,
        kind='mesh-repair-report',
        mesh=mesh_ref,
        spec=spec_ref,
        pre=pre if pre is not None else _metrics(open_boundary_loops=1),
        post=post if post is not None else _metrics(open_boundary_loops=0),
        volume_delta=volume_delta,
        status=status,
    )
    if operations is not None:
        doc['operations'] = operations
    return doc


class MeshRepairReportConsistencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mesh_ref = _write_ref(self.root, 'mesh.glb', b'synthetic-mesh-payload')

    def _run_cli(self, report_doc: dict, *, extra_args: list[str] | None = None):
        report_path = self.root / 'report.json'
        report_path.write_text(json.dumps(report_doc), encoding='utf-8')
        cmd = [sys.executable, str(ROOT / 'scripts' / 'mesh_repair.py'),
               'validate', '--file', str(report_path)]
        if extra_args:
            cmd.extend(extra_args)
        return subprocess.run(cmd, capture_output=True, text=True)

    def _assert_cli_rejected(self, report_doc: dict, expected_asset_fragment: str) -> dict:
        run = self._run_cli(report_doc)
        self.assertEqual(run.returncode, 2, f'Expected exit 2, got {run.returncode}: {run.stdout}')
        payload = json.loads(run.stderr)
        self.assertFalse(payload['ok'])
        error = payload['error']
        self.assertIn(expected_asset_fragment, str(error.get('asset', '')),
                      f'Unexpected error report: {error}')
        return error

    def test_reproduces_issue_942_wrong_operation_and_excessive_triangles(self) -> None:
        spec_doc = _spec(
            self.mesh_ref,
            max_vertices=8,
            max_triangles=4,
            operations=[dict(type='voxel_remesh', voxel_size=0.1, grid_dimensions=[2, 2, 2])],
        )
        spec_ref = _write_json_ref(self.root, 'spec.json', spec_doc)
        report_doc = _report(
            self.mesh_ref,
            spec_ref,
            status='completed',
            operations=[dict(type='fill_holes', status='completed')],
            pre=_metrics(vertices=8, triangles=11, open_boundary_loops=1),
            post=_metrics(vertices=8, triangles=12, open_boundary_loops=0),
            volume_delta=None,
        )
        self._assert_cli_rejected(report_doc, '/operations/0/type')

    def test_matching_case_at_exact_limits_passes(self) -> None:
        spec_doc = _spec(self.mesh_ref, max_vertices=8, max_triangles=12)
        spec_ref = _write_json_ref(self.root, 'spec.json', spec_doc)
        report_doc = _report(
            self.mesh_ref,
            spec_ref,
            status='completed',
            operations=[
                dict(type='fill_holes', status='completed'),
                dict(type='voxel_remesh', status='completed'),
            ],
            pre=_metrics(vertices=8, triangles=11, open_boundary_loops=1),
            post=_metrics(vertices=8, triangles=12, open_boundary_loops=0),
        )
        run = self._run_cli(report_doc)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_operation_order_mismatch_is_rejected(self) -> None:
        spec_doc = _spec(self.mesh_ref)
        spec_ref = _write_json_ref(self.root, 'spec.json', spec_doc)
        report_doc = _report(
            self.mesh_ref,
            spec_ref,
            operations=[
                dict(type='voxel_remesh', status='completed'),
                dict(type='fill_holes', status='completed'),
            ],
        )
        self._assert_cli_rejected(report_doc, '/operations/0/type')

    def test_omitted_operation_step_is_rejected(self) -> None:
        spec_doc = _spec(self.mesh_ref)
        spec_ref = _write_json_ref(self.root, 'spec.json', spec_doc)
        report_doc = _report(
            self.mesh_ref,
            spec_ref,
            operations=[dict(type='fill_holes', status='completed')],
        )
        self._assert_cli_rejected(report_doc, '/operations')

    def test_omitted_operations_field_on_completed_report_with_spec_is_rejected(self) -> None:
        spec_doc = _spec(self.mesh_ref)
        spec_ref = _write_json_ref(self.root, 'spec.json', spec_doc)
        report_doc = _report(self.mesh_ref, spec_ref, operations=None)
        self._assert_cli_rejected(report_doc, '/operations')

    def test_extra_operation_step_is_rejected(self) -> None:
        spec_doc = _spec(
            self.mesh_ref,
            operations=[dict(type='fill_holes', max_hole_edges=32)],
        )
        spec_ref = _write_json_ref(self.root, 'spec.json', spec_doc)
        report_doc = _report(
            self.mesh_ref,
            spec_ref,
            operations=[
                dict(type='fill_holes', status='completed'),
                dict(type='voxel_remesh', status='completed'),
            ],
        )
        self._assert_cli_rejected(report_doc, '/operations/1')

    def test_incomplete_operation_in_completed_report_is_rejected(self) -> None:
        spec_doc = _spec(self.mesh_ref)
        spec_ref = _write_json_ref(self.root, 'spec.json', spec_doc)
        report_doc = _report(
            self.mesh_ref,
            spec_ref,
            status='completed',
            operations=[
                dict(type='fill_holes', status='completed'),
                dict(type='voxel_remesh', status='skipped'),
            ],
        )
        self._assert_cli_rejected(report_doc, '/operations/1/status')

    def test_excessive_vertex_count_is_rejected(self) -> None:
        spec_doc = _spec(self.mesh_ref, max_vertices=8, max_triangles=12)
        spec_ref = _write_json_ref(self.root, 'spec.json', spec_doc)
        report_doc = _report(
            self.mesh_ref,
            spec_ref,
            operations=[
                dict(type='fill_holes', status='completed'),
                dict(type='voxel_remesh', status='completed'),
            ],
            post=_metrics(vertices=9, triangles=12),
        )
        self._assert_cli_rejected(report_doc, '/post/vertices')

    def test_excessive_triangle_count_is_rejected(self) -> None:
        spec_doc = _spec(self.mesh_ref, max_vertices=8, max_triangles=12)
        spec_ref = _write_json_ref(self.root, 'spec.json', spec_doc)
        report_doc = _report(
            self.mesh_ref,
            spec_ref,
            operations=[
                dict(type='fill_holes', status='completed'),
                dict(type='voxel_remesh', status='completed'),
            ],
            post=_metrics(vertices=8, triangles=13),
        )
        self._assert_cli_rejected(report_doc, '/post/triangles')

    def test_unavailable_counts_are_not_treated_as_zero(self) -> None:
        spec_doc = _spec(self.mesh_ref, max_vertices=8, max_triangles=12)
        spec_ref = _write_json_ref(self.root, 'spec.json', spec_doc)
        ops = [
            dict(type='fill_holes', status='completed'),
            dict(type='voxel_remesh', status='completed'),
        ]
        # Unavailable vertices (null) must fail.
        null_verts = _report(self.mesh_ref, spec_ref, operations=ops,
                             post=_metrics(vertices=None, triangles=12))
        error = self._assert_cli_rejected(null_verts, '/post/vertices')
        self.assertIn('EVIDENCE', error['code'])

        # Unavailable triangles (omitted) must fail.
        post_no_tris = _metrics(vertices=8, triangles=12)
        del post_no_tris['triangles']
        missing_tris = _report(self.mesh_ref, spec_ref, operations=ops, post=post_no_tris)
        error = self._assert_cli_rejected(missing_tris, '/post/triangles')
        self.assertIn('EVIDENCE', error['code'])

        # Measured zero counts are distinct and valid within limits.
        measured_zero = _report(self.mesh_ref, spec_ref, operations=ops,
                                post=_metrics(vertices=0, triangles=0))
        run = self._run_cli(measured_zero)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_hash_correct_non_spec_file_is_rejected(self) -> None:
        # Valid JSON object, right hash/bytes, but not a mesh-repair-spec.
        non_spec_ref = _write_json_ref(self.root, 'not-a-spec.json', {'hello': 'world'})
        report_doc = _report(
            self.mesh_ref,
            non_spec_ref,
            operations=[dict(type='fill_holes', status='completed')],
        )
        self._assert_cli_rejected(report_doc, '/spec')

        # Valid JSON array with matching hash/bytes.
        array_ref = _write_json_ref(self.root, 'array.json', [1, 2, 3])
        report_doc = _report(self.mesh_ref, array_ref, operations=[])
        self._assert_cli_rejected(report_doc, '/spec')

    def test_hash_correct_invalid_spec_is_rejected_with_spec_location(self) -> None:
        bad_spec = _spec(
            self.mesh_ref,
            operations=[
                dict(type='voxel_remesh', voxel_size=0.1, grid_dimensions=[2, 2, 2]),
                dict(type='fill_holes', max_hole_edges=8),
            ],
        )
        bad_spec_ref = _write_json_ref(self.root, 'bad-spec.json', bad_spec)
        report_doc = _report(
            self.mesh_ref,
            bad_spec_ref,
            operations=[
                dict(type='voxel_remesh', status='completed'),
                dict(type='fill_holes', status='completed'),
            ],
        )
        self._assert_cli_rejected(report_doc, '/spec/operations/1/type')

    def test_hash_correct_corrupt_json_spec_is_rejected(self) -> None:
        corrupt_ref = _write_ref(self.root, 'corrupt.json', b'{not valid json')
        report_doc = _report(
            self.mesh_ref,
            corrupt_ref,
            operations=[dict(type='fill_holes', status='completed')],
        )
        self._assert_cli_rejected(report_doc, '/spec')

    def test_tampered_spec_bytes_are_rejected(self) -> None:
        spec_doc = _spec(self.mesh_ref)
        spec_ref = _write_json_ref(self.root, 'spec.json', spec_doc)
        (self.root / 'spec.json').write_bytes(b' ' * spec_ref['bytes'])
        report_doc = _report(
            self.mesh_ref,
            spec_ref,
            operations=[
                dict(type='fill_holes', status='completed'),
                dict(type='voxel_remesh', status='completed'),
            ],
        )
        self._assert_cli_rejected(report_doc, '/spec/sha256')

    def test_failed_run_and_null_spec_remain_valid(self) -> None:
        spec_doc = _spec(self.mesh_ref, max_vertices=4, max_triangles=4)
        spec_ref = _write_json_ref(self.root, 'spec.json', spec_doc)
        failed_doc = _report(
            self.mesh_ref,
            spec_ref,
            status='failed',
            operations=[
                dict(type='fill_holes', status='failed'),
                dict(type='voxel_remesh', status='skipped'),
            ],
            post=_metrics(vertices=None, triangles=None),
        )
        run = self._run_cli(failed_doc)
        self.assertEqual(run.returncode, 0, run.stderr)

        null_spec_doc = _report(self.mesh_ref, None, status='completed')
        run = self._run_cli(null_spec_doc)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_structural_only_does_not_read_spec_file(self) -> None:
        # Missing spec file still passes structural-only validation.
        missing_spec_ref = dict(path='missing-spec.json', bytes=42, sha256='0' * 64)
        report_doc = _report(
            self.mesh_ref,
            missing_spec_ref,
            operations=[dict(type='fill_holes', status='completed')],
        )
        run = self._run_cli(report_doc, extra_args=['--structural-only'])
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_spec_is_read_once_and_bounded_by_max_json_bytes(self) -> None:
        spec_doc = _spec(self.mesh_ref)
        spec_ref = _write_json_ref(self.root, 'spec.json', spec_doc)
        report_doc = _report(
            self.mesh_ref,
            spec_ref,
            operations=[
                dict(type='fill_holes', status='completed'),
                dict(type='voxel_remesh', status='completed'),
            ],
        )
        opened: list[str] = []
        real_open = Path.open

        def tracking_open(path_self: Path, *args, **kwargs):
            opened.append(path_self.name)
            return real_open(path_self, *args, **kwargs)

        with mock.patch.object(Path, 'open', tracking_open):
            mrc.validate_report(report_doc, root=self.root, verify_bytes=True)
        self.assertEqual(opened.count('spec.json'), 1)

        padded_spec = _write_ref(
            self.root,
            'padded-spec.json',
            json.dumps(spec_doc).encode('utf-8') + b' ' * 1024,
        )
        padded_report = _report(
            self.mesh_ref,
            padded_spec,
            operations=[
                dict(type='fill_holes', status='completed'),
                dict(type='voxel_remesh', status='completed'),
            ],
        )
        with mock.patch.object(mrc, 'MAX_JSON_BYTES', 1024):
            with self.assertRaises(RigError) as caught:
                mrc.validate_report(padded_report, root=self.root, verify_bytes=True)
            self.assertEqual(caught.exception.report['asset'], '/spec/bytes')

    def test_capabilities_lists_report_to_spec_semantics_as_implemented(self) -> None:
        import mesh_repair
        caps = mesh_repair.capabilities()
        self.assertIn('report-to-spec-semantics', caps['implemented'])
        self.assertNotIn('report-to-spec-semantics', caps['unavailable'])
        self.assertIn('mesh-repair-execution', caps['unavailable'])


if __name__ == '__main__':
    unittest.main()
