"""Run a deterministic, offline OpenCAD handoff and measurement demonstration.

The fixture is indexed triangle data, not CAD output. This command exercises
the STEP handoff's explicit Z-up millimeter conversion and the canonical mesh
measurement APIs without invoking CAD, Blender, archive, or validation tools.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from opencad_manifold import solid_measure_report
from opencad_step import TessellatedPart, prepare_parts
from opencad_tolerance import wall_thickness_report


FIXTURE_ID = 'z-up-multipart-boxes-v1'
DIMENSIONS_MM = (('wall-4mm', (40, 20, 4)), ('wall-2mm', (40, 20, 2)))
MIN_WALL_MM = 3.0


def _box(name, dimensions):
    """Build an outward-wound indexed rectangular shell in source Z-up axes."""
    x, y, z = dimensions
    points = np.array(((0, 0, 0), (x, 0, 0), (x, y, 0), (0, y, 0),
                       (0, 0, z), (x, 0, z), (x, y, z), (0, y, z)), dtype=np.float64)
    triangles = np.array(((0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
                          (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
                          (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)), dtype=np.int64)
    return TessellatedPart(name, points, triangles)


def fixture_parts():
    """Return fresh indexed parts for the deterministic multipart fixture."""
    return [_box(name, dimensions) for name, dimensions in DIMENSIONS_MM]


def _canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _input_record(part):
    payload = {'name': part.name, 'points': part.points.tolist(), 'triangles': part.triangles.tolist()}
    return {'name': part.name, 'sha256': hashlib.sha256(_canonical_bytes(payload)).hexdigest()}


def build_acceptance():
    inputs = fixture_parts()
    input_hashes = [_input_record(part) for part in inputs]
    fixture_digest = hashlib.sha256(_canonical_bytes({'id': FIXTURE_ID, 'inputs': input_hashes})).hexdigest()
    prepared = prepare_parts(inputs, unit='mm', linear_deflection=0.1, angular_deflection=0.1)
    records = []
    checks = []
    for part_record, mesh, (name, dimensions) in zip(prepared.parts, prepared.geometry.meshes, DIMENSIONS_MM):
        solid = solid_measure_report(mesh)
        wall = wall_thickness_report(mesh, min_wall_mm=MIN_WALL_MM)
        volume = solid['components'][0]['signed_volume_m3']
        expected_volume = dimensions[0] * dimensions[1] * dimensions[2] / 1_000_000_000
        bounds = part_record['bounds_m']
        extent = [bounds['maximum'][axis] - bounds['minimum'][axis] for axis in range(3)]
        expected_extent = [dimensions[0] / 1000, dimensions[2] / 1000,
                           dimensions[1] / 1000]
        extent_ok = all(abs(actual - expected) <= 1e-12
                        for actual, expected in zip(extent, expected_extent))
        volume_ok = volume is not None and abs(volume - expected_volume) <= max(1e-15, expected_volume * 1e-12)
        thickness_ok = wall['sampled_minimum_mm'] is not None and abs(
            wall['sampled_minimum_mm'] - dimensions[2]) <= 1e-9
        tolerance_passed = not wall['violations']
        expected_tolerance = dimensions[2] >= MIN_WALL_MM
        tolerance_match = tolerance_passed == expected_tolerance
        checks.extend((extent_ok, volume_ok, thickness_ok, tolerance_match))
        records.append({'id': part_record['id'], 'name': name,
                        'source_dimensions_mm': list(dimensions), 'bounds_m': bounds,
                        'solid_measure': solid, 'wall_thickness': wall,
                        'tolerance': {'min_wall_mm': MIN_WALL_MM, 'passed': tolerance_passed,
                                      'expected_passed': expected_tolerance,
                                      'matches_expectation': tolerance_match,
                                      'violations': wall['violations']},
                        'analytical_outcomes': {'bounds_match': extent_ok,
                                                'volume_match': volume_ok,
                                                'sampled_thickness_match': thickness_ok}})
    passed = all(checks)
    return {'kind': 'opencad-offline-acceptance', 'schema_version': 1,
            'fixture': {'id': FIXTURE_ID, 'sha256': fixture_digest, 'input_hashes': input_hashes,
                        'source_basis': 'right-handed-z-up', 'unit': 'mm'},
            'parts': records,
            'stages': {'fixture_checks': {'executed': True, 'passed': passed,
                                          'description': 'Indexed fixture conversion, bounds, component volume, and sampled wall checks.'},
                       'cad': {'executed': False, 'status': 'not run; fixture input is already tessellated'},
                       'blender': {'executed': False, 'status': 'not run'},
                       'archive': {'executed': False, 'status': 'not run'},
                       'external_validation': {'executed': False, 'status': 'not run'}}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True, type=Path,
                        help='new directory in which acceptance.json will be written')
    args = parser.parse_args(argv)
    try:
        args.destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error('--destination must name a new directory')
    report = build_acceptance()
    (args.destination / 'acceptance.json').write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    print(f"Wrote {args.destination / 'acceptance.json'}")
    return 0 if report['stages']['fixture_checks']['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
