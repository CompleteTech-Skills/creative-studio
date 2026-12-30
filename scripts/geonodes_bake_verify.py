"""Offline verification of UV and color channels in a static Geometry Nodes GLB.

Canonical and imported meshes must have matching IDs, ordered triangle faces,
and ordered corner positions. Channel comparisons operate on face corners, so
coincident positions duplicated at a UV seam remain independent observations.
Float UV storage uses an absolute tolerance of 1e-6. Normalized byte colors
use one byte step (1/255) plus a small floating point allowance.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from rig_import import load_character_model

POSITION_TOLERANCE = 1e-6
UV_TOLERANCE = 1e-6
COLOR_TOLERANCE = 1 / 255 + 1e-7


def _fail(message: str) -> None:
    raise ValueError(message)


def _channel_values(mesh, channel: str, label: str) -> np.ndarray:
    if channel not in mesh.attributes:
        _fail(f"mesh {label!r}: missing required channel {channel}")
    values = np.asarray(mesh.attributes[channel])
    width = 2 if channel == "TEXCOORD_0" else 4
    if channel == "COLOR_0" and values.ndim == 2 and values.shape[1] == 3:
        values = np.column_stack((values, np.ones(len(values))))
    if values.ndim != 2 or values.shape[1] != width or len(values) != len(mesh.positions):
        _fail(f"mesh {label!r} channel {channel}: expected {len(mesh.positions)} vertex-aligned values with {width} components")
    if not np.isfinite(values).all():
        _fail(f"mesh {label!r} channel {channel}: contains non-finite values")
    if channel == "COLOR_0" and values.dtype.kind in "ui":
        values = values.astype(float) / np.iinfo(values.dtype).max
    else:
        values = values.astype(float)
    return values


def _unique_meshes(geometry, side: str) -> dict[str, object]:
    result = {}
    for mesh in geometry.meshes:
        if not mesh.id or mesh.id in result:
            _fail(f"{side} geometry has an empty or duplicate mesh ID {mesh.id!r}")
        result[mesh.id] = mesh
    return result


def verify_round_trip(canonical_geometry, glb_path: str | Path, *,
                      channels: Iterable[str] = ("TEXCOORD_0", "COLOR_0"),
                      uv_tolerance: float = UV_TOLERANCE,
                      color_tolerance: float = COLOR_TOLERANCE) -> dict:
    """Verify requested channels after reopening a supplied static GLB.

    ``canonical_geometry`` is a ``rig_models.Geometry`` with vertex-aligned
    channel arrays. Mesh IDs come from the exporter's ``hatchMeshId`` extras.
    The result reports maximum absolute errors; mismatches raise ``ValueError``
    with mesh and channel context.
    """
    requested = tuple(channels)
    if not requested or any(c not in ("TEXCOORD_0", "COLOR_0") for c in requested):
        _fail("channels must contain TEXCOORD_0 and/or COLOR_0")
    if len(set(requested)) != len(requested):
        _fail("channels must not contain duplicates")
    if not np.isfinite([uv_tolerance, color_tolerance]).all() or min(uv_tolerance, color_tolerance) < 0:
        _fail("channel tolerances must be finite and non-negative")

    imported = load_character_model(glb_path)
    if imported.skeleton is not None or imported.clips:
        _fail("supplied GLB must be static geometry without a skeleton or animation")
    source_meshes = _unique_meshes(canonical_geometry, "canonical")
    actual_meshes = _unique_meshes(imported.geometry, "imported")
    if set(source_meshes) != set(actual_meshes):
        missing = sorted(set(source_meshes) - set(actual_meshes))
        extra = sorted(set(actual_meshes) - set(source_meshes))
        _fail(f"mesh correspondence changed: missing imported meshes {missing}; unexpected imported meshes {extra}")

    total_triangles = 0
    maximum_errors = {channel: 0.0 for channel in requested}
    per_mesh = {}
    for mesh_id, source in source_meshes.items():
        actual = actual_meshes[mesh_id]
        if source.triangles.shape != actual.triangles.shape:
            _fail(f"mesh {mesh_id!r}: topology changed (triangle counts or face shape differ)")
        src_faces = np.asarray(source.triangles, dtype=np.int64)
        dst_faces = np.asarray(actual.triangles, dtype=np.int64)
        if src_faces.ndim != 2 or src_faces.shape[1] != 3:
            _fail(f"mesh {mesh_id!r}: canonical topology is not triangular")
        if ((src_faces.size and (src_faces.min() < 0 or src_faces.max() >= len(source.positions))) or
                (dst_faces.size and (dst_faces.min() < 0 or dst_faces.max() >= len(actual.positions)))):
            _fail(f"mesh {mesh_id!r}: topology references a missing vertex")
        src_corners = np.asarray(source.positions, dtype=float)[src_faces]
        dst_corners = np.asarray(actual.positions, dtype=float)[dst_faces]
        position_error = np.abs(src_corners - dst_corners)
        if not np.isfinite(position_error).all() or (position_error.size and position_error.max() > POSITION_TOLERANCE):
            _fail(f"mesh {mesh_id!r}: topology/corner correspondence changed (positions exceed {POSITION_TOLERANCE:g})")

        channel_errors = {}
        for channel in requested:
            src = _channel_values(source, channel, mesh_id)[src_faces]
            dst = _channel_values(actual, channel, mesh_id)[dst_faces]
            if src.shape != dst.shape:
                _fail(f"mesh {mesh_id!r} channel {channel}: corner shape changed")
            error = np.abs(src - dst)
            maximum = float(error.max()) if error.size else 0.0
            tolerance = uv_tolerance if channel == "TEXCOORD_0" else color_tolerance
            if not np.isfinite(error).all() or maximum > tolerance:
                _fail(f"mesh {mesh_id!r} channel {channel}: corner values differ (max error {maximum:.9g}, tolerance {tolerance:.9g})")
            channel_errors[channel] = maximum
            maximum_errors[channel] = max(maximum_errors[channel], maximum)
        per_mesh[mesh_id] = channel_errors
        total_triangles += len(src_faces)
    return {"meshes": len(source_meshes), "triangles": total_triangles,
            "channels": list(requested), "max_errors": maximum_errors,
            "mesh_errors": per_mesh}
