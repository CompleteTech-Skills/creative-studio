"""Bounded compound collision proxy generation for native multipart geometry.

Builds a physics-contract ``compound`` ColliderShape by delegating each part
or disconnected indexed face component to ``model3d_colliders.build_convex_collider``.
Coincident vertices belonging to separate parts or independently indexed face
components are never welded together. No concave decomposition tool or physics
solver is invoked.
"""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np

from model3d_colliders import build_convex_collider
from model3d_topology import face_components
from physics_contracts import validate_contract
from rig_contracts import merge_limits
from rig_models import Geometry, Mesh


MAX_COMPOUND_CHILDREN = 64


def _identity_transform() -> dict:
    return {'translation': [0.0, 0.0, 0.0], 'rotation': [0.0, 0.0, 0.0, 1.0]}


def _estimate_point_bytes(positions) -> int:
    if (not isinstance(positions, np.ndarray) or positions.ndim != 2
            or positions.shape[1:] != (3,) or positions.dtype.kind not in 'fiu'):
        raise ValueError('Native positions must be a numeric Nx3 array.')
    return len(positions) * (3 * (positions.dtype.itemsize + 8) + 96)


def _validate_transforms(transforms, mesh_ids: set[str]) -> dict[str, dict]:
    if transforms is None:
        return {}
    if not isinstance(transforms, dict):
        raise ValueError('transforms must be a mapping of mesh id to Transform.')
    validated: dict[str, dict] = {}
    for key, value in transforms.items():
        if not isinstance(key, str) or key not in mesh_ids:
            raise ValueError(f'Unknown transform target mesh id: {key!r}.')
        copied = copy.deepcopy(value)
        validate_contract(copied, 'Transform')
        validated[key] = copied
    return validated


def _extract_component_mesh(mesh: Mesh, face_ids: np.ndarray) -> Mesh:
    selected_faces = mesh.triangles[face_ids]
    # Group strictly by integer vertex indices, never by XYZ coordinates.
    vertex_ids, inverse = np.unique(selected_faces, return_inverse=True)
    local_positions = mesh.positions[vertex_ids].copy()
    local_triangles = inverse.reshape(-1, 3).astype(np.int64, copy=False)
    return Mesh(
        mesh.id,
        local_positions,
        local_triangles,
        name=mesh.name or mesh.id,
        region=mesh.region,
        source_node=mesh.source_node,
    )


def _collect_children(meshes: list[Mesh], mode: str, limits: dict) -> list[dict]:
    descriptors: list[dict] = []
    total_input_vertices = 0
    total_input_triangles = 0
    total_input_bytes = 0

    for mesh in meshes:
        if mode == 'part':
            point_bytes = _estimate_point_bytes(mesh.positions)
            total_input_vertices += len(mesh.positions)
            total_input_triangles += len(mesh.triangles)
            total_input_bytes += point_bytes
            if (total_input_vertices > limits['vertices']
                    or total_input_triangles > limits['triangles']
                    or total_input_bytes > limits['memory_bytes']):
                raise ValueError('Aggregate compound input exceeds configured geometry or memory budget.')
            descriptors.append({
                'child_id': mesh.id,
                'source_mesh': mesh,
                'sub_mesh': mesh,
                'component_index': None,
            })
            if len(descriptors) > MAX_COMPOUND_CHILDREN:
                raise ValueError(
                    f'Compound collider exceeds physics contract limit of {MAX_COMPOUND_CHILDREN} children.'
                )
        else:
            point_bytes = _estimate_point_bytes(mesh.positions)
            if point_bytes > limits['memory_bytes']:
                raise ValueError('Aggregate compound input exceeds configured geometry or memory budget.')
            try:
                components = face_components(mesh, limits=limits)
            except Exception as exc:
                raise ValueError(f'Failed to inspect face components for mesh {mesh.id!r}: {exc}') from exc
            if not components:
                raise ValueError(f'Mesh {mesh.id!r} has no indexed faces to split into components.')
            if len(descriptors) + len(components) > MAX_COMPOUND_CHILDREN:
                raise ValueError(
                    f'Compound collider exceeds physics contract limit of {MAX_COMPOUND_CHILDREN} children.'
                )
            for comp_index, face_ids in enumerate(components):
                sub_mesh = _extract_component_mesh(mesh, face_ids)
                sub_bytes = _estimate_point_bytes(sub_mesh.positions)
                total_input_vertices += len(sub_mesh.positions)
                total_input_triangles += len(sub_mesh.triangles)
                total_input_bytes += sub_bytes
                if (total_input_vertices > limits['vertices']
                        or total_input_triangles > limits['triangles']
                        or total_input_bytes > limits['memory_bytes']):
                    raise ValueError('Aggregate compound input exceeds configured geometry or memory budget.')
                descriptors.append({
                    'child_id': f'{mesh.id}:c{comp_index}',
                    'source_mesh': mesh,
                    'sub_mesh': sub_mesh,
                    'component_index': comp_index,
                })

    if not descriptors:
        raise ValueError('Compound collider requires at least one child.')
    if len(descriptors) > MAX_COMPOUND_CHILDREN:
        raise ValueError(
            f'Compound collider exceeds physics contract limit of {MAX_COMPOUND_CHILDREN} children.'
        )
    return descriptors


def build_compound_collider(
    geometry: Geometry,
    *,
    mode: str,
    method: str = 'numpy',
    transforms: dict[str, dict] | None = None,
    limits: dict | None = None,
) -> dict:
    """Build a bounded compound ``ColliderShape`` from native multipart Geometry.

    ``mode`` must be chosen explicitly:
    - ``'part'`` builds one proxy per named mesh part in ``geometry.meshes``.
    - ``'component'`` splits disconnected indexed face components within each
      part via ``model3d_topology.face_components`` and builds one proxy per
      component.

    Traversal is bounded to the physics contract's 64-child maximum before any
    hull generation runs. Hull count and per-child measurements are returned
    alongside the contract-validated ``shape``.
    """
    if mode not in ('part', 'component'):
        raise ValueError("mode must be explicitly set to 'part' or 'component'.")
    if method not in ('numpy', 'scipy'):
        raise ValueError("method must be 'numpy' or 'scipy'.")
    limits = merge_limits(limits)

    if not isinstance(geometry, Geometry) or not isinstance(geometry.meshes, list):
        raise ValueError('Expected a native Geometry with a mesh list.')
    if not geometry.meshes:
        raise ValueError('Compound collider requires at least one mesh part.')
    if len(geometry.meshes) > MAX_COMPOUND_CHILDREN:
        raise ValueError(
            f'Compound collider exceeds physics contract limit of {MAX_COMPOUND_CHILDREN} children.'
        )

    seen_ids: set[str] = set()
    for mesh in geometry.meshes:
        if not isinstance(mesh, Mesh):
            raise ValueError('Expected every entry in Geometry.meshes to be a native Mesh.')
        if not isinstance(mesh.id, str) or not mesh.id:
            raise ValueError('Every mesh part must have a non-empty string id.')
        if mesh.id in seen_ids:
            raise ValueError(f'Duplicate mesh id in Geometry: {mesh.id!r}.')
        seen_ids.add(mesh.id)

    validated_transforms = _validate_transforms(transforms, seen_ids)
    ordered_meshes = sorted(
        geometry.meshes,
        key=lambda item: (item.id, item.name or '', item.source_node),
    )

    descriptors = _collect_children(ordered_meshes, mode, limits)

    remaining_vertices = limits['vertices']
    remaining_triangles = limits['triangles']
    remaining_memory = limits['memory_bytes']

    contract_children: list[dict] = []
    child_measurements: list[dict] = []
    total_volume = 0.0
    total_vertices = 0
    total_triangles = 0

    for descriptor in descriptors:
        child_id = descriptor['child_id']
        source_mesh = descriptor['source_mesh']
        sub_mesh = descriptor['sub_mesh']
        comp_index = descriptor['component_index']

        if remaining_vertices <= 0 or remaining_triangles <= 0 or remaining_memory <= 0:
            raise ValueError('Aggregate compound output exceeds configured geometry or memory budget.')

        child_limits = dict(
            limits,
            vertices=remaining_vertices,
            triangles=remaining_triangles,
            memory_bytes=remaining_memory,
        )
        try:
            child_result = build_convex_collider(sub_mesh, method=method, limits=child_limits)
        except ValueError as exc:
            raise ValueError(f'Failed to build proxy for {child_id!r}: {exc}') from exc

        child_mesh = child_result['mesh']
        if comp_index is not None:
            child_mesh = replace(child_mesh, id=f'{child_id}_col', name=f'{child_id}_col')

        out_vertices = len(child_mesh.positions)
        out_triangles = len(child_mesh.triangles)
        out_bytes = _estimate_point_bytes(child_mesh.positions)

        remaining_vertices -= out_vertices
        remaining_triangles -= out_triangles
        remaining_memory -= out_bytes
        if remaining_vertices < 0 or remaining_triangles < 0 or remaining_memory < 0:
            raise ValueError('Aggregate compound output exceeds configured geometry or memory budget.')

        transform = copy.deepcopy(validated_transforms.get(source_mesh.id, _identity_transform()))
        contract_children.append({
            'transform': transform,
            'shape': child_result['shape'],
        })
        child_measurements.append({
            'id': child_id,
            'source_id': source_mesh.id,
            'source_name': source_mesh.name or source_mesh.id,
            'source_node': source_mesh.source_node,
            'region': source_mesh.region,
            'component_index': comp_index,
            'transform': copy.deepcopy(transform),
            'mesh': child_mesh,
            'method': child_result['method'],
            'volume_m3': child_result['volume_m3'],
            'inertia_approx': child_result['inertia_approx'],
            'vertex_count': out_vertices,
            'triangle_count': out_triangles,
            'source_vertex_count': len(sub_mesh.positions),
            'source_triangle_count': len(sub_mesh.triangles),
        })
        total_volume += child_result['volume_m3']
        total_vertices += out_vertices
        total_triangles += out_triangles

    shape = {'type': 'compound', 'children': contract_children}
    validate_contract(shape, 'ColliderShape')

    return {
        'shape': shape,
        'hull_count': len(contract_children),
        'mode': mode,
        'method': method,
        'total_volume_m3': total_volume,
        'total_vertices': total_vertices,
        'total_triangles': total_triangles,
        'children': child_measurements,
    }
