"""Parametric architectural environment kits built from native Model3D solids.

Dimensions and coordinates use canonical Y-up meters. A bay's span is its
outside-to-outside width, so neighboring bays meet at their post outer faces.
"""
from __future__ import annotations

import math
import json
import numbers
from pathlib import Path
import argparse
import sys

import numpy as np

from model3d_interchange import export_mesh
from opencad_manifold import solid_measure_report
from model3d_primitives import primitive
from rig_models import Geometry, Mesh


def _positive(value, name):
    if (not isinstance(value, numbers.Real) or isinstance(value, bool)
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f'{name} must be a finite positive number.')
    return float(value)


def _box(name, width, height, depth, center=(0.0, 0.0, 0.0), angle=0.0):
    """Create a closed box, optionally rotated in the XY plane."""
    base = primitive('box', {'width': width, 'height': height, 'depth': depth},
                     name=name, normal_mode='smooth').mesh
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    positions = np.asarray(base.positions) @ rotation.T + np.asarray(center)
    positions.setflags(write=False)
    attributes = dict(base.attributes)
    if 'NORMAL' in attributes:
        normals = np.asarray(attributes['NORMAL']) @ rotation.T
        normals.setflags(write=False)
        attributes['NORMAL'] = normals
    return Mesh(base.id, positions, base.triangles, attributes=attributes, name=name)


def build_truss_railing_bay(span_m=2.0, height_m=1.2, depth_m=0.12,
                            post_thickness_m=0.08, rail_thickness_m=0.06,
                            toe_kick_height_m=0.12):
    """Build a single solid-part truss railing bay as a native Model3D Geometry.

    The outer post faces lie at +/- span_m/2. Rails, braces and toe-kick fit
    between the inside post faces. Every named part is a closed solid.
    """
    span = _positive(span_m, 'span_m')
    height = _positive(height_m, 'height_m')
    depth = _positive(depth_m, 'depth_m')
    post = _positive(post_thickness_m, 'post_thickness_m')
    rail = _positive(rail_thickness_m, 'rail_thickness_m')
    toe = _positive(toe_kick_height_m, 'toe_kick_height_m')
    opening = span - 2.0 * post
    if opening <= 0:
        raise ValueError('Post thickness leaves no usable bay opening.')
    if height <= max(post, rail, toe) or height <= 2 * rail + toe:
        raise ValueError('Height leaves no usable opening above the toe-kick and rails.')

    left_x, right_x = -span / 2 + post / 2, span / 2 - post / 2
    middle_y = (height + toe + rail) / 2
    top_y = height - rail / 2
    brace_bottom = toe + rail / 2
    brace_top = height - 1.5 * rail
    brace_rise = brace_top - brace_bottom
    if brace_rise <= 0:
        raise ValueError('Height leaves no usable opening for diagonal bracing.')

    meshes = [
        _box('post_left', post, height, depth, (left_x, height / 2, 0.0)),
        _box('post_right', post, height, depth, (right_x, height / 2, 0.0)),
        _box('top_rail', opening, rail, depth, (0.0, top_y, 0.0)),
        _box('mid_rail', opening, rail, depth, (0.0, middle_y, 0.0)),
        _box('toe_kick', opening, toe, depth, (0.0, toe / 2, 0.0)),
    ]
    diagonal_length = math.hypot(opening, brace_rise)
    angle = math.atan2(brace_rise, opening)
    meshes.extend([
        _box('brace_left', diagonal_length, rail, depth,
             (0.0, (brace_bottom + brace_top) / 2, 0.0), angle),
        _box('brace_right', diagonal_length, rail, depth,
             (0.0, (brace_bottom + brace_top) / 2, 0.0), -angle),
    ])
    # Catch malformed primitive output at the generator boundary before it can
    # be published as a reusable environment asset.
    for mesh in meshes:
        report = solid_measure_report(mesh)
        if (report['signed_volume_m3'] is None or report['signed_volume_m3'] <= 0
                or report['nonmanifold_vertices']
                or any(report['topology'][key] for key in (
                    'boundary_edges', 'nonmanifold_edges', 'inconsistent_edges',
                    'degenerate_faces', 'isolated_vertices', 'duplicate_positions'))):
            raise ValueError(f'{mesh.name} is not a closed outward solid.')
    return Geometry(meshes, [dict(name='truss-railing-bay', pbrMetallicRoughness=dict(
        baseColorFactor=[0.55, 0.58, 0.62, 1.0], metallicFactor=0.35, roughnessFactor=0.65))])


def export_truss_railing_bay(destination, **dimensions):
    """Build and export a bay GLB directory using the native Model3D exporter."""
    geometry = build_truss_railing_bay(**dimensions)
    return export_mesh(geometry, Path(destination), format='glb')


def main(argv=None):
    """Export a bay from a JSON parameter preset to a new GLB directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset', required=True, help='JSON object with bay dimensions in meters.')
    parser.add_argument('--destination', required=True, help='New GLB export directory.')
    args = parser.parse_args(argv)
    try:
        preset = json.loads(Path(args.preset).read_text(encoding='utf-8'))
        if not isinstance(preset, dict):
            raise ValueError('Preset must be a JSON object of bay dimensions.')
        allowed = {'span_m', 'height_m', 'depth_m', 'post_thickness_m',
                   'rail_thickness_m', 'toe_kick_height_m'}
        if set(preset) - allowed or not preset:
            raise ValueError('Preset must contain only bay dimension fields.')
        manifest = export_truss_railing_bay(args.destination, **preset)
        print(json.dumps(manifest, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError) as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
