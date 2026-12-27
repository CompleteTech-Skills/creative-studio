"""Deterministic single-joint rotational PD tracking in canonical XYZW coordinates.

Angular velocity, error and torque are expressed in the fixed parent frame.
Inertia is an isotropic scalar in kg m^2; this is not a rigid-body solver.
Each target is held for one step. Returned states include the initial state;
returned torques and saturation flags correspond to the following steps.
"""
from dataclasses import dataclass
import math
from numbers import Real
import sys

import numpy as np


@dataclass(frozen=True)
class PDConfig:
    kp: float
    kd: float
    max_torque: float
    inertia: float
    dt: float
    alpha: float

    def __post_init__(self):
        for name in ('kp', 'kd', 'max_torque', 'inertia', 'dt', 'alpha'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite number')
            object.__setattr__(self, name, float(value))
        if not (0 <= self.kp <= 1e6 and 0 <= self.kd <= 1e6 and
                0 <= self.max_torque <= 1e6 and 1e-6 <= self.inertia <= 1e6 and
                1e-6 <= self.dt <= 1 and 0 <= self.alpha <= 1):
            raise ValueError('physical parameters outside supported bounds')


def _vector(value, shape, name):
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'invalid {name}') from exc
    if array.shape != shape or not np.isfinite(array).all() or np.max(np.abs(array), initial=0) > 1e6:
        raise ValueError(f'invalid {name}')
    return array.copy()


def _unit(value):
    norm = np.linalg.norm(value)
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError('quaternion must have nonzero finite norm')
    return value / norm


def _multiply(a, b):
    return np.r_[a[3]*b[:3] + b[3]*a[:3] + np.cross(a[:3], b[:3]),
                 a[3]*b[3] - np.dot(a[:3], b[:3])]


def _error(target, current):
    delta = _unit(_multiply(target, np.r_[-current[:3], current[3]]))
    # Choose a deterministic axis at exactly 180 degrees, including q versus -q.
    if delta[3] < 0 or (delta[3] == 0 and delta[np.argmax(np.abs(delta[:3]))] < 0):
        delta = -delta
    length = np.linalg.norm(delta[:3])
    if length < 1e-15:
        return 2 * delta[:3]
    return delta[:3] * (2 * math.atan2(length, delta[3]) / length)


def track_joint(targets, initial_rotation, initial_angular_velocity, config):
    """Track sampled rotations using capped parent-frame torque and semi-implicit Euler.

    Alpha scales the requested PD torque before the magnitude cap. Targets have
    shape (N,4), N between 1 and 100000. Outputs are NumPy arrays: rotations
    (N+1,4), angular_velocities (N+1,3), torques (N,3), saturated (N,).
    Excessively large or nonfinite computed states raise ValueError. Stability
    depends on the chosen timestep and gains; no convergence guarantee is made.
    """
    if not isinstance(config, PDConfig):
        raise ValueError('config must be a PDConfig')
    try:
        targets = np.asarray(targets, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid targets') from exc
    if targets.ndim != 2 or targets.shape[1] != 4 or not 1 <= len(targets) <= 100000:
        raise ValueError('targets must have shape (N,4) with bounded N')
    if not np.isfinite(targets).all() or np.max(np.abs(targets)) > 1e6:
        raise ValueError('invalid targets')
    targets = np.array([_unit(q) for q in targets])
    q = _unit(_vector(initial_rotation, (4,), 'initial rotation'))
    omega = _vector(initial_angular_velocity, (3,), 'initial angular velocity')
    rotations = np.empty((len(targets)+1, 4))
    velocities = np.empty((len(targets)+1, 3))
    torques = np.empty((len(targets), 3))
    saturated = np.zeros(len(targets), dtype=bool)
    rotations[0], velocities[0] = q, omega
    # Lift even the smallest subnormal cap into the normal range so hypot
    # cannot round a multi-axis excess away at subnormal precision.
    scale_up = 2.0**52 if 0 < config.max_torque < sys.float_info.min else 1.0
    scaled_cap = config.max_torque * scale_up
    for i, target in enumerate(targets):
        torque = config.alpha * (config.kp * _error(target, q) - config.kd * omega)
        scaled = torque * scale_up if scale_up != 1.0 else torque
        magnitude = math.hypot(*scaled)
        if magnitude > scaled_cap:
            torque = (scaled / magnitude) * config.max_torque
            # Component rounding can put the scaled vector back above the cap.
            while math.hypot(*(torque * scale_up)) > scaled_cap:
                torque = np.array([math.nextafter(component, 0.0) for component in torque])
            saturated[i] = True
        omega = omega + torque * (config.dt / config.inertia)
        if not np.isfinite(omega).all() or np.max(np.abs(omega)) > 1e6:
            raise ValueError('angular velocity exceeds numerical bounds')
        speed = math.hypot(*omega)
        angle = speed * config.dt
        if speed:
            scale = config.dt / 2 if angle < 1e-15 else math.sin(angle / 2) / speed
            step = np.r_[omega * scale, math.cos(angle / 2)]
            q = _unit(_multiply(step, q))
        rotations[i+1], velocities[i+1], torques[i] = q, omega, torque
    return dict(rotations=rotations, angular_velocities=velocities, torques=torques, saturated=saturated)
