"""Offline authoring helpers for bilateral POSITION morph targets."""
from __future__ import annotations

import math

import numpy as np

from rig_errors import require
from rig_facial import create_morph_target


_MAX_TOLERANCE_M = 1e-4
_MAX_BUCKET_CANDIDATES = 64


def _mesh_and_position(rig, mesh_id: str, morph_name: str):
    """Resolve one native mesh and its exact named POSITION target."""
    matches = [mesh for mesh in rig.geometry.meshes if mesh.id == mesh_id]
    require(len(matches) == 1, 'RIG_MORPH_MESH',
            'Morph authoring requires one exact native mesh ID.', asset=mesh_id,
            expected='one mesh', observed=len(matches))
    mesh = matches[0]
    require(isinstance(morph_name, str) and morph_name in mesh.morphs,
            'RIG_MORPH_MISSING', 'The named morph target does not exist on this mesh.',
            asset=f'{mesh_id}::{morph_name}')
    target = mesh.morphs[morph_name]
    require(isinstance(target, dict) and 'POSITION' in target,
            'RIG_MORPH_POSITION', 'The named morph target has no POSITION displacement.',
            asset=f'{mesh_id}::{morph_name}')
    try:
        delta = np.asarray(target['POSITION'], dtype=float)
        positions = np.asarray(mesh.positions, dtype=float)
    except (TypeError, ValueError, OverflowError):
        require(False, 'RIG_MORPH_TOPOLOGY',
                'Native mesh and morph POSITION values must be numeric arrays.',
                asset=f'{mesh_id}::{morph_name}')
    require(delta.shape == positions.shape and np.isfinite(delta).all(),
            'RIG_MORPH_TOPOLOGY', 'Morph POSITION values must be finite and match the exact mesh topology.',
            asset=f'{mesh_id}::{morph_name}')
    require(np.isfinite(positions).all(),
            'RIG_MORPH_TOPOLOGY', 'Native mesh positions must be finite and match morph topology.',
            asset=mesh_id)
    return mesh, delta


def split_morph(rig, mesh_id: str, morph_name: str, falloff_m: float, *,
                positive_x_side: str = 'left', left_name: str | None = None,
                right_name: str | None = None):
    """Split a POSITION displacement into complementary smooth X-side targets.

    ``positive_x_side`` declares which output receives the positive-X side of
    the mesh. Within the falloff band, the positive-side contribution follows
    cubic smoothstep; the opposite contribution is its exact complement.
    """
    mesh, delta = _mesh_and_position(rig, mesh_id, morph_name)
    require(isinstance(falloff_m, (int, float)) and not isinstance(falloff_m, bool)
            and math.isfinite(falloff_m) and falloff_m > 0,
            'RIG_MORPH_FALLOFF', 'Split falloff must be finite and positive.')
    require(positive_x_side in ('left', 'right'), 'RIG_MORPH_SIDE',
            'Positive X must map explicitly to left or right.', observed=positive_x_side)
    left_name = left_name if left_name is not None else morph_name + 'Left'
    right_name = right_name if right_name is not None else morph_name + 'Right'
    require(left_name != right_name and left_name != morph_name and right_name != morph_name,
            'RIG_MORPH_CONFLICT', 'Split outputs need distinct names separate from their source.',
            asset=mesh_id)
    require(left_name not in mesh.morphs and right_name not in mesh.morphs,
            'RIG_MORPH_EXISTS', 'A split output name already exists on this mesh.', asset=mesh_id)

    x = np.asarray(mesh.positions[:, 0], dtype=float)
    t = np.clip((x + float(falloff_m)) / (2.0 * float(falloff_m)), 0.0, 1.0)
    positive_weight = t * t * (3.0 - 2.0 * t)
    left_weight = positive_weight if positive_x_side == 'left' else 1.0 - positive_weight
    left = delta * left_weight[:, None]
    # Derive the second output from the first so reconstruction follows the
    # same floating-point subtraction as the complementary partition.
    right = delta - left
    updated = create_morph_target(mesh, left_name, deltas=left)
    updated = create_morph_target(updated, right_name, deltas=right)
    return updated, left_name, right_name


def _reflected_lookup(positions: np.ndarray, tolerance: float):
    """Return deterministic reflected partners with bounded bucket scanning."""
    cells: dict[tuple[int, int, int], list[int]] = {}
    for index, point in enumerate(positions):
        key = tuple(np.floor(point / tolerance).astype(np.int64))
        cells.setdefault(key, []).append(index)

    partners = np.full(len(positions), -1, dtype=np.int64)
    unmatched: list[int] = []
    ambiguous: list[int] = []
    for index, point in enumerate(positions):
        reflected = point.copy()
        reflected[0] = -reflected[0]
        center = np.floor(reflected / tolerance).astype(np.int64)
        found: list[tuple[float, int]] = []
        checks = 0
        overflow = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    bucket = cells.get((int(center[0] + dx), int(center[1] + dy), int(center[2] + dz)), ())
                    for candidate in bucket:
                        checks += 1
                        if checks > _MAX_BUCKET_CANDIDATES:
                            overflow = True
                            break
                        distance = float(np.linalg.norm(positions[candidate] - reflected))
                        if distance <= tolerance:
                            found.append((distance, candidate))
                    if overflow:
                        break
                if overflow:
                    break
            if overflow:
                break
        found.sort(key=lambda item: (item[0], item[1]))
        if overflow or len(found) > 1:
            ambiguous.append(index)
        elif not found:
            unmatched.append(index)
        else:
            partners[index] = found[0][1]
    return partners, unmatched, ambiguous


def mirror_morph(rig, mesh_id: str, source_name: str, target_name: str, *,
                 tolerance_m: float = _MAX_TOLERANCE_M):
    """Reflect one named POSITION target across X=0 using unique vertex pairs."""
    mesh, source = _mesh_and_position(rig, mesh_id, source_name)
    require(isinstance(tolerance_m, (int, float)) and not isinstance(tolerance_m, bool)
            and math.isfinite(tolerance_m) and 0 < tolerance_m <= _MAX_TOLERANCE_M,
            'RIG_MORPH_TOLERANCE', 'Mirror tolerance must be finite, positive and at most 0.0001 m.',
            expected=f'(0, {_MAX_TOLERANCE_M}]', observed=tolerance_m)
    require(isinstance(target_name, str) and target_name and target_name != source_name,
            'RIG_MORPH_CONFLICT', 'Mirror output needs a distinct nonempty target name.', asset=mesh_id)
    require(target_name not in mesh.morphs, 'RIG_MORPH_EXISTS',
            'The mirror output name already exists on this mesh.', asset=f'{mesh_id}::{target_name}')
    partners, unmatched, ambiguous = _reflected_lookup(np.asarray(mesh.positions, dtype=float), float(tolerance_m))
    if not unmatched and not ambiguous:
        # A valid reflected map is an involution, including self-paired seam
        # vertices. Report collisions instead of silently reusing a source.
        counts = np.bincount(partners, minlength=len(partners))
        collisions = np.flatnonzero(counts > 1).tolist()
        nonreciprocal = np.flatnonzero(partners[partners] != np.arange(len(partners))).tolist()
        ambiguous = sorted(set(collisions + nonreciprocal))
    require(not unmatched and not ambiguous, 'RIG_MORPH_MIRROR_MATCH',
            'Reflected vertex lookup must be one-to-one with no unmatched or ambiguous vertices.',
            asset=mesh_id, expected='one unique reflected vertex per vertex',
            observed={'unmatched': unmatched[:32], 'unmatched_count': len(unmatched),
                      'ambiguous': ambiguous[:32], 'ambiguous_count': len(ambiguous),
                      'candidate_limit': _MAX_BUCKET_CANDIDATES})
    mirrored = source[partners].copy()
    mirrored[:, 0] *= -1.0
    return create_morph_target(mesh, target_name, deltas=mirrored)
