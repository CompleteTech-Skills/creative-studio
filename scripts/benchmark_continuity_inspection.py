#!/usr/bin/env python3
"""Measure bounded continuity inspection and comparison of generated assets.

Normal mode uses 24 by 24 grids and five samples; quick mode uses 4 by 4
grids and one sample. Fixtures are generated before timing. Allocation peaks
are Python allocations tracked by tracemalloc, not process RSS or native
allocations made by NumPy and other compiled libraries.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_studio import measure
from continuity_inspection import inspect_asset, compare_assets
from rig_gltf import GltfBuilder


def _fixture(root: Path, name: str, size: int, *, external: bool, changed: bool = False):
    """Write a deterministic indexed grid GLB or local-buffer glTF fixture."""
    builder = GltfBuilder()
    positions = []
    for y in range(size + 1):
        for x in range(size + 1):
            z = 0.125 if changed and x == size and y == size else 0.0
            positions.append([x / size, y / size, z])
    indices = []
    for y in range(size):
        for x in range(size):
            a = y * (size + 1) + x
            b, c, d = a + 1, a + size + 1, a + size + 2
            indices.extend((a, b, d, a, d, c))
    pos = builder.accessor(positions, 'VEC3', target=34962, bounds=True)
    ind = builder.accessor(indices, 'SCALAR', component=5123, target=34963)
    builder.json.update(meshes=[dict(primitives=[dict(attributes=dict(POSITION=pos), indices=ind)])],
                        nodes=[dict(mesh=0)], scenes=[dict(nodes=[0])])
    path = root / name
    if external:
        payload = bytes(builder.binary)
        buffer_name = path.stem + '.bin'
        builder.json['buffers'] = [dict(byteLength=len(payload), uri=buffer_name)]
        (root / buffer_name).write_bytes(payload)
        path.write_text(json.dumps(builder.json, separators=(',', ':')) + '\n', encoding='utf-8')
    else:
        builder.write(path)
    return path


def _pin(root: Path, path: Path):
    return dict(id=path.stem, version='1.0.0', path=path.relative_to(root).as_posix(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), kind='mesh')


def _request(root: Path, path: Path, *, dependency: Path | None = None):
    deps = [] if dependency is None else [_pin(root, dependency)]
    return dict(source=_pin(root, path), dependencies=deps)


def _verified_inspection(root, request, vertices, triangles):
    result = inspect_asset(root, **request)
    report = result['inspection']
    observed_vertices = sum(mesh['positions']['shape'][0] for mesh in report.get('meshes', []))
    observed_triangles = sum(mesh['triangles']['shape'][0] for mesh in report.get('meshes', []))
    if (not result.get('sha256') or report.get('status') not in
            ('partial', 'inspected-supported-data') or observed_vertices != vertices or
            observed_triangles != triangles):
        raise RuntimeError('inspection receipt did not match the fixture geometry')
    return result


def _verified_comparison(root, left, right, same_geometry):
    result = compare_assets(root, left, right)
    receipts = (result.get('left'), result.get('right'))
    if (result.get('geometry_identity') is not same_geometry or
            any(not isinstance(receipt, dict) or not receipt.get('sha256') or
                not isinstance(receipt.get('inspection'), dict) for receipt in receipts)):
        raise RuntimeError('comparison receipt did not match the expected geometry outcome')
    return result


def run(quick=False):
    repeats = 1 if quick else 5
    size = 4 if quick else 24
    vertices, triangles = (size + 1) ** 2, 2 * size ** 2
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        glb = _fixture(root, 'grid.glb', size, external=False)
        external = _fixture(root, 'grid.gltf', size, external=True)
        changed = _fixture(root, 'grid-changed.glb', size, external=False, changed=True)
        glb_request = _request(root, glb)
        external_request = _request(root, external, dependency=root / 'grid.bin')
        changed_request = _request(root, changed)
        # Validate fixtures and expected comparison before counting successful samples.
        _verified_inspection(root, glb_request, vertices, triangles)
        _verified_inspection(root, external_request, vertices, triangles)
        _verified_comparison(root, glb_request, changed_request, False)
        measurements = {
            'inspect_glb': measure(lambda: _verified_inspection(root, glb_request, vertices, triangles), repeats),
            'inspect_external_buffer_gltf': measure(
                lambda: _verified_inspection(root, external_request, vertices, triangles), repeats),
            'compare_glb_with_external_buffer_gltf': measure(
                lambda: _verified_comparison(root, glb_request, external_request, True), repeats),
            'compare_controlled_geometry_change': measure(
                lambda: _verified_comparison(root, glb_request, changed_request, False), repeats),
        }
        files = [glb, changed, external, root / 'grid.bin']
        hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
        input_bytes = {path.name: path.stat().st_size for path in files}
    return {
        'schema_version': 1, 'quick': bool(quick),
        'fixture': {'grid_cells_per_side': size, 'vertices': vertices, 'triangles': triangles,
                    'controlled_change': 'one corner vertex moves 0.125 units on Z',
                    'input_bytes': input_bytes, 'dependency_sha256': hashes},
        'runtime': {'python': platform.python_version(), 'implementation': platform.python_implementation(),
                    'platform': platform.system(), 'machine': platform.machine(),
                    'numpy': importlib.metadata.version('numpy'),
                    'Pillow': importlib.metadata.version('Pillow')},
        'measurement': {'repeats': repeats, 'elapsed': 'perf_counter wall time with tracemalloc enabled',
                        'p95': 'nearest rank', 'peak_bytes': 'maximum tracemalloc peak across samples',
                        'fixture_creation_and_initial_validation': 'outside timed regions; per-sample receipt verification is timed',
                        'allocation_scope': 'Python allocations tracked by tracemalloc; excludes process RSS and native allocations'},
        'operations': measurements,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report = run(args.quick)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
