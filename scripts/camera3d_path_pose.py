"""Evaluate Camera3D poses along a shared rail at exact frame/subframe times.

Conventions:
- Right-handed, Y-up world in meters; column vectors; ``world = parent @ local``.
- Quaternions use ``[x, y, z, w]`` order and must be unit length.
- Camera-local ``-Z`` is forward (viewing axis), ``+Y`` is up, ``+X`` is right.
- World-space reference ``up`` defaults to ``(0, 1, 0)``. For ``tangent`` and
  ``target`` orientation modes, a viewing direction parallel to ``up`` fails
  with a ``RIG_DIRECTION`` diagnostic from ``camera3d_math.look_at``.

Timing uses the exact million-tick clock helpers from ``animation3d_time``.
Sampling is half-open ``[0, duration_frames)`` unless ``terminal=True``, which
admits the exact closing boundary ``(duration_frames, 0)``. This module reuses
``camera3d_rail.RailSampler`` and ``camera3d_math``; it intentionally excludes
collision avoidance, smoothing, and backend export.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import numpy as np

from animation3d_time import frame_position, rate, shot_time
from camera3d_contracts import validate
import camera3d_math as cam_math
from camera3d_rail import RailSampler
from rig_errors import require
import rig_math

DEFAULT_UP = (0.0, 1.0, 0.0)
IDENTITY_QUAT = (0.0, 0.0, 0.0, 1.0)


class PathPoseSampler:
    """Reusable evaluator turning a validated Camera3D path into exact poses."""

    def __init__(self, path, *, tolerance=1e-8, max_depth=18):
        self.path = validate(deepcopy(path), 'path')
        self.fps = rate(self.path['fps'])
        self.duration_frames = self.path['duration_frames']
        self.duration_seconds = Fraction(self.duration_frames) / self.fps
        self.rail_mode = 'distance' if self.path['speed'] == 'arc-length' else 'parameter'
        self.rail = RailSampler(self.path, tolerance=tolerance, max_depth=max_depth)

    def _normalize_time(self, time):
        frame_position(time)
        return {
            'frame': time['frame'],
            'subframe_ticks': time.get('subframe_ticks', 0),
        }

    def _resolve_parent(self, parent_transform):
        space = self.path['space']
        if space == 'parent':
            require(
                parent_transform is not None,
                'CAMERA_PATH_PARENT',
                'Parent-space path requires a supplied parent transform.',
                stage='camera3d',
                expected='rigid 4x4 affine matrix',
                observed=None,
                correction='Supply parent_transform for paths with space="parent".',
            )
            return cam_math.world_transform(
                {'translation': [0.0, 0.0, 0.0], 'rotation': list(IDENTITY_QUAT), 'scale': [1, 1, 1]},
                parent=parent_transform,
            )
        require(
            parent_transform is None,
            'CAMERA_PATH_SPACE',
            'World-space path must not receive a parent transform.',
            stage='camera3d',
            expected=None,
            observed='parent_transform',
            correction='Omit parent_transform or author the path with space="parent".',
        )
        return None

    def sample(
        self,
        time,
        *,
        terminal=False,
        parent_transform=None,
        rotation=None,
        target_position=None,
        up=DEFAULT_UP,
        max_iterations=48,
    ) -> dict:
        """Evaluate the camera pose at an exact ``{'frame', 'subframe_ticks'}`` time."""
        normalized_time = self._normalize_time(time)
        elapsed = shot_time(
            normalized_time,
            0,
            self.duration_frames,
            self.path['fps'],
            terminal=terminal,
        )
        fraction = elapsed / self.duration_seconds
        is_terminal = (fraction == 1)

        parent_matrix = self._resolve_parent(parent_transform)
        rail_sample = self.rail.sample(
            float(fraction),
            mode=self.rail_mode,
            max_iterations=max_iterations,
        )
        local_pos = rail_sample['position']
        local_tangent = rail_sample['tangent']
        orientation = self.path['orientation']

        if orientation == 'authored':
            require(
                rotation is not None,
                'CAMERA_PATH_ORIENTATION',
                'Authored path orientation requires an explicit rotation quaternion.',
                stage='camera3d',
                expected='unit XYZW quaternion',
                observed=None,
                correction='Supply rotation as a normalized [x, y, z, w] quaternion.',
            )
            local_rot = cam_math.quaternion_normalize(rotation).tolist()
            world_mat = cam_math.world_transform(
                {'translation': local_pos, 'rotation': local_rot, 'scale': [1, 1, 1]},
                parent=parent_matrix,
            )
            world_pos = world_mat[:3, 3]
            world_rot = rig_math.matrix_quaternion(world_mat)
        elif orientation == 'tangent':
            require(
                local_tangent is not None,
                'CAMERA_PATH_TANGENT',
                'Path tangent is degenerate at the requested time.',
                stage='camera3d',
                expected='nonzero unit tangent vector',
                observed=None,
                correction='Remove repeated/stationary control points at this sample or use authored/target orientation.',
            )
            if parent_matrix is not None:
                world_pos = cam_math.local_to_world(local_pos, parent_matrix)
                world_tangent = cam_math.target_offset([0.0, 0.0, 0.0], local_tangent, transform=parent_matrix)
            else:
                world_pos = np.asarray(local_pos, dtype=np.float64)
                world_tangent = np.asarray(local_tangent, dtype=np.float64)
            world_rot = cam_math.look_at(world_pos, cam_math.add(world_pos, world_tangent), up=up)
            world_mat = cam_math.world_transform(
                {'translation': world_pos.tolist(), 'rotation': world_rot.tolist(), 'scale': [1, 1, 1]},
            )
        elif orientation == 'target':
            require(
                target_position is not None,
                'CAMERA_PATH_TARGET',
                'Target path orientation requires an explicitly resolved target position.',
                stage='camera3d',
                expected='world-space 3-vector target position',
                observed=None,
                correction='Resolve the path target reference at the requested time and pass target_position.',
            )
            if parent_matrix is not None:
                world_pos = cam_math.local_to_world(local_pos, parent_matrix)
            else:
                world_pos = np.asarray(local_pos, dtype=np.float64)
            world_rot = cam_math.look_at(world_pos, target_position, up=up)
            world_mat = cam_math.world_transform(
                {'translation': world_pos.tolist(), 'rotation': world_rot.tolist(), 'scale': [1, 1, 1]},
            )
        else:
            raise ValueError(f'camera3d unsupported path orientation: {orientation}')

        world_forward = -world_mat[:3, 2]
        world_up = world_mat[:3, 1]
        return {
            'time': normalized_time,
            'seconds': elapsed,
            'duration_seconds': self.duration_seconds,
            'fraction': fraction,
            'terminal': is_terminal,
            'speed': self.path['speed'],
            'space': self.path['space'],
            'orientation': orientation,
            'length': rail_sample['length'],
            'total_length': self.rail.length,
            'curvature': rail_sample['curvature'],
            'local_position': [float(x) for x in local_pos],
            'local_tangent': None if local_tangent is None else [float(x) for x in local_tangent],
            'transform': {
                'translation': [float(x) for x in world_pos],
                'rotation': [float(x) for x in world_rot],
                'scale': [1, 1, 1],
            },
            'world_matrix': world_mat.tolist(),
            'forward': [float(x) for x in world_forward],
            'up': [float(x) for x in world_up],
        }


def sample_path_pose(
    path,
    time,
    *,
    terminal=False,
    parent_transform=None,
    rotation=None,
    target_position=None,
    up=DEFAULT_UP,
    tolerance=1e-8,
    max_depth=18,
    max_iterations=48,
) -> dict:
    """One-shot helper to evaluate a single pose on a Camera3D path document."""
    return PathPoseSampler(path, tolerance=tolerance, max_depth=max_depth).sample(
        time,
        terminal=terminal,
        parent_transform=parent_transform,
        rotation=rotation,
        target_position=target_position,
        up=up,
        max_iterations=max_iterations,
    )
