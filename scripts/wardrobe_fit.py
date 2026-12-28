"""Fit socket-local rigid geometry to a rest-pose rig, in meters.

The authored origin is the socket anchor. Its axes are the socket axes and
its bone axis must coincide with the target bone direction in that frame.
Reference span and radius describe the authoring rig. The radius is the median
vertex distance to the bone axis in a mid-span slab of the selected body meshes;
callers must select relevant rest-pose geometry, excluding clothing and caps.
The returned geometry is in world space; the returned socket is the unmodified
native socket transform and must not be applied to that geometry again.
"""
from copy import deepcopy
import math

import numpy as np

from rig_attachments import socket_world
from rig_errors import require
from rig_math import EPS, IDENTITY_Q, decompose, qmatrix, transform_points
from rig_skeleton import bone_tail, evaluate_fk


def fit_wearable(rig, geometry, socket_id, reference_span, reference_radius, *,
                 mode='rigid_uniform', body_meshes):
    """Return (world-space Geometry, socket matrix), without changing inputs.

    Uniform mode uses the span ratio on all axes. Anisotropic mode uses that
    ratio along the bone and the measured cross-section ratio perpendicular to
    it. Socket orientation composes the world bone rotation and attachment
    rotation, independently of their scales; the anchor is the native socket
    position. Body measurement uses undeformed rest geometry, not a posed mesh.
    """
    socket = socket_world(rig, None, socket_id)
    require(mode in ('rigid_uniform', 'anisotropic_bone_span'), 'RIG_WARDROBE_MODE', 'Unsupported fitting mode.')
    for value in (reference_span, reference_radius):
        require(isinstance(value, (int, float)) and math.isfinite(value) and value > EPS,
                'RIG_WARDROBE_REFERENCE', 'Reference span and radius must be positive and finite.')
    # socket_world resolves duplicate IDs to the last attachment.
    entry = next(s for s in reversed(rig.manifest['attachments']) if s['id'] == socket_id)
    world = evaluate_fk(rig.skeleton)
    head = world[entry['bone']][:3, 3]
    tail = bone_tail(rig.skeleton, entry['bone'], world, world)
    span = float(np.linalg.norm(tail - head))
    require(math.isfinite(span) and span > EPS, 'RIG_WARDROBE_SPAN', 'Target bone span is degenerate.')
    axis = (tail - head) / span
    rotation = (qmatrix(decompose(world[entry['bone']])['rotation']) @
                qmatrix(entry['transform'].get('rotation', IDENTITY_Q)))
    local_axis = rotation.T @ axis
    axial = span / reference_span
    radial = axial
    if mode == 'anisotropic_bone_span':
        ids = set(body_meshes)
        meshes = rig.geometry.by_id()
        require(bool(ids) and ids <= meshes.keys(), 'RIG_WARDROBE_BODY', 'Select existing body meshes for the cross section.')
        points = np.concatenate([np.asarray(meshes[name].positions, dtype=float) for name in sorted(ids)])
        require(points.ndim == 2 and points.shape[1] == 3 and np.isfinite(points).all(),
                'RIG_WARDROBE_BODY', 'Body positions must be finite 3D points.')
        delta = points - head
        along = delta @ axis
        slab = delta[np.abs(along - span / 2) <= span * .1]
        require(len(slab) > 0, 'RIG_WARDROBE_BODY', 'No body vertices in the mid-span slab.')
        distances = np.linalg.norm(slab - np.outer(slab @ axis, axis), axis=1)
        radius = float(np.median(distances))
        require(math.isfinite(radius) and radius > EPS, 'RIG_WARDROBE_BODY', 'Body cross section is degenerate.')
        radial = radius / reference_radius
    local_scale = radial * np.eye(3) + (axial - radial) * np.outer(local_axis, local_axis)
    linear = rotation @ local_scale
    transform = np.eye(4)
    transform[:3, :3] = linear
    transform[:3, 3] = socket[:3, 3]
    result = deepcopy(geometry)
    for mesh, original in zip(result.meshes, geometry.meshes):
        # Break dictionary aliases before transforming; deepcopy preserves them.
        mesh.attributes = deepcopy(original.attributes)
        mesh.morphs = {name: deepcopy(target) for name, target in original.morphs.items()}
        mesh.positions = transform_points(transform, mesh.positions)
        # Direction morphs share their base vector's normalization denominator.
        for semantic, matrix in (('NORMAL', np.linalg.inv(linear)), ('TANGENT', linear.T)):
            if semantic not in mesh.attributes:
                require(not any(semantic in target for target in mesh.morphs.values()),
                        'RIG_WARDROBE_ATTRIBUTE', 'Direction morph needs its base attribute.')
                continue
            base = np.asarray(mesh.attributes[semantic], dtype=float)
            transformed = base[:, :3] @ matrix
            lengths = np.linalg.norm(transformed, axis=1, keepdims=True)
            require(np.all(lengths > EPS), 'RIG_WARDROBE_ATTRIBUTE', 'Direction cannot be zero.')
            mesh.attributes[semantic] = (np.column_stack((transformed / lengths, base[:, 3]))
                                         if semantic == 'TANGENT' else transformed / lengths)
            for target in mesh.morphs.values():
                if semantic in target:
                    target[semantic] = np.asarray(target[semantic]) @ matrix / lengths
        for target in mesh.morphs.values():
            if 'POSITION' in target:
                target['POSITION'] = np.asarray(target['POSITION']) @ linear.T
    return result, socket.copy()
