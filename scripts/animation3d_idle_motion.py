"""Deterministic, editable breathing and torso sway for an explicitly chosen rig."""
from __future__ import annotations

import hashlib
import math
from numbers import Real

import numpy as np

from animation3d_poses import validate_pose
from rig_animation import clip_from_poses
from rig_errors import require
from rig_math import qmul, quaternion
from rig_models import RigAsset
from rig_skeleton import neutral_pose

MAX_SAMPLES = 100_000
MAX_PERIOD_SECONDS = 3600.0


def _finite_real(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))


def _settings(rig, bones, seed, amplitude, period, duration, fps):
    require(isinstance(bones, (list, tuple)) and bones and
            all(isinstance(name, str) and name for name in bones),
            'ANIMATION_IDLE_BONES', 'Select one or more torso bone IDs explicitly.')
    require(len(set(bones)) == len(bones), 'ANIMATION_IDLE_BONES', 'Selected torso bones must be unique.')
    known = {bone['id'] for bone in rig.skeleton['bones']}
    missing = set(bones) - known
    require(not missing, 'ANIMATION_IDLE_BONES', 'A selected torso bone is unavailable.', observed=sorted(missing))
    require(rig.skeleton['root'] not in bones, 'ANIMATION_IDLE_BONES',
            'Root placement is preserved; select torso bones below the root.')
    require(type(seed) is int and 0 <= seed <= 2**32 - 1,
            'ANIMATION_IDLE_SEED', 'Seed must be an unsigned 32-bit integer.')
    require(_finite_real(amplitude) and 0 <= amplitude <= 0.5,
            'ANIMATION_IDLE_AMPLITUDE', 'Amplitude must be between zero and 0.5 radians.')
    require(_finite_real(period) and 0 < period <= MAX_PERIOD_SECONDS,
            'ANIMATION_IDLE_PERIOD', 'Period must be positive and no longer than 3600 seconds.')
    limits = rig.manifest.get('limits', {})
    require(_finite_real(duration) and
            0 < duration <= limits.get('duration', 3600),
            'ANIMATION_IDLE_DURATION', 'Duration must be positive and within the rig limit.')
    require(type(fps) is int and 1 <= fps <= limits.get('fps', 240),
            'ANIMATION_IDLE_FPS', 'Frame rate must be a whole number within the rig limit.')
    count = int(math.ceil(duration * fps)) + 1
    require(count <= MAX_SAMPLES and count * len(bones) * 3 <= limits.get('keyframes', 1_000_000),
            'ANIMATION_IDLE_SAMPLES', 'Requested motion exceeds the sample or rig keyframe budget.')


def _phase(seed, bone):
    payload = f'{seed}:{bone}'.encode('utf-8')
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big')
    return (value / 2**64) * math.tau


def sample_idle_motion(rig: RigAsset, time: float, *, bones, seed=0, amplitude=0.08,
                       period=4.0, duration_seconds=4.0, fps=24, enabled=True) -> dict:
    """Return a checked rest-relative breathing/sway pose at exact seconds ``time``.

    The breathing and sway envelopes are zero at the clip's endpoints. Each
    selected bone receives deterministic seed-derived phase and a small tapered
    share of the amplitude. Unselected channels, including the root, stay at rest.
    """
    _settings(rig, bones, seed, amplitude, period, duration_seconds, fps)
    require(type(enabled) is bool, 'ANIMATION_IDLE_ENABLED', 'Enabled must be a boolean.')
    require(_finite_real(time) and 0 <= time <= duration_seconds,
            'ANIMATION_IDLE_TIME', 'Sample time must be finite and inside the clip duration.')
    pose = neutral_pose(rig.skeleton, 'idle-motion-sample')
    if not enabled:
        return validate_pose(rig, pose)
    time, duration_seconds, period, amplitude = map(float, (time, duration_seconds, period, amplitude))
    count = len(bones)
    for index, name in enumerate(bones):
        phase = _phase(seed, name)
        cycle = math.tau * time / period + phase
        # Two independent, smooth low-frequency components suggest breath and sway.
        envelope = math.sin(math.pi * time / duration_seconds) if duration_seconds else 0.0
        breath = amplitude * envelope * math.sin(cycle)
        sway = amplitude * 0.35 * envelope * math.sin(cycle * 0.5 + phase)
        weight = (count - index) / count
        x = breath * weight
        y = sway * weight
        qx = [math.sin(x / 2), 0, 0, math.cos(x / 2)]
        qy = [0, math.sin(y / 2), 0, math.cos(y / 2)]
        delta = quaternion(qmul(qx, qy))
        rest = next(b['rest']['rotation'] for b in rig.skeleton['bones'] if b['id'] == name)
        pose['bones'][name] = {'rotation': quaternion(qmul(rest, delta)).tolist()}
    return validate_pose(rig, pose)


def bake_idle_motion(rig: RigAsset, *, bones, seed=0, amplitude=0.08, period=4.0,
                     duration_seconds=4.0, fps=24, enabled=True, identifier='idle-motion') -> dict:
    """Bake deterministic native editable rotation tracks for selected torso bones."""
    _settings(rig, bones, seed, amplitude, period, duration_seconds, fps)
    require(type(enabled) is bool, 'ANIMATION_IDLE_ENABLED', 'Enabled must be a boolean.')
    duration = float(duration_seconds)
    times = [min(duration, frame / fps) for frame in range(int(math.ceil(duration * fps)) + 1)]
    if times[-1] != duration:
        times.append(duration)
    poses = [sample_idle_motion(rig, time, bones=bones, seed=seed, amplitude=amplitude,
                                period=period, duration_seconds=duration_seconds,
                                fps=fps, enabled=enabled) for time in times]
    clip = clip_from_poses(rig, identifier, times, poses, fps=fps, loop=False,
                           root_motion='in-place')
    # clip_from_poses validates the native channels and rig's playback contract.
    return clip
