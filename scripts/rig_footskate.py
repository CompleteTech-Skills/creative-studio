"""Sampled IK foot contact cleanup for explicit time intervals.

Intervals are inclusive in seconds. Each pin uses the source endpoint's XZ at
its start and the requested floor height. Transition ramps lie outside stance;
measurements describe the rebuilt clip at the generated sample times only.
"""
from copy import deepcopy
import math

import numpy as np

from rig_animation import clip_from_poses, evaluate_animation, validate_animation
from rig_errors import require
from rig_ik import solve_ik, validate_chain
from rig_skeleton import evaluate_fk


def cleanup_footskate(rig, clip, chain, intervals, *, floor_y=0., blend_frames=2):
    """Return a baked clip and final-FK diagnostics for caller-selected stances.

    The source's live contacts and constraints are evaluated when sampling; live
    contacts are baked away. Constraints remain active on the rebuilt clip.
    Drift and pin errors are measured after rebuilding and evaluating that clip.
    """
    clip = rig.clips[clip] if isinstance(clip, str) else clip
    validate_animation(rig, clip)
    validate_chain(rig.skeleton, chain)
    require(isinstance(floor_y, (int, float)) and math.isfinite(floor_y),
            'RIG_CONTACT_FLOOR', 'Floor height must be finite.')
    require(type(blend_frames) is int and blend_frames >= 0,
            'RIG_CONTACT_BLEND', 'Blend frames must be a nonnegative integer.')
    windows = []
    for interval in intervals:
        require(isinstance(interval, (tuple, list)) and len(interval) == 2 and
                all(isinstance(t, (int, float)) and math.isfinite(t) for t in interval),
                'RIG_CONTACT_INTERVAL', 'Each interval needs two finite times.')
        start, end = map(float, interval)
        require(0 <= start < end <= clip['duration'], 'RIG_CONTACT_INTERVAL', 'Interval is outside the clip or empty.')
        windows.append((start, end))
    windows.sort()
    require(all(a[1] < b[0] for a, b in zip(windows, windows[1:])),
            'RIG_CONTACT_CONFLICT', 'Inclusive stance intervals cannot overlap or touch.')
    if not windows:
        return dict(clip=deepcopy(clip), windows=[], unreachable=[])

    fps = clip['fps']; duration = clip['duration']; ramp = blend_frames / fps
    times = {0., float(duration)}
    times.update(i / fps for i in range(int(math.floor(duration * fps)) + 1))
    times.update(t for track in clip['tracks'] for t in track['times'])
    for start, end in windows:
        times.update((start, end, max(0., start-ramp), min(duration, end+ramp)))
    times = sorted(times)
    endpoint = chain['bones'][-1]
    def source(t):
        return evaluate_animation(rig, clip, t, _validated=True)['pose']
    def position(pose):
        return evaluate_fk(rig.skeleton, pose)[endpoint][:3, 3]
    pins = []
    for start, _ in windows:
        p = position(source(start)).copy(); p[1] = floor_y; pins.append(p)
    constraints = rig.manifest.get('controllers', {}).get('constraints', [])
    poses = []; unreachable = []
    for t in times:
        pose = source(t)
        choices = []
        for i, (start, end) in enumerate(windows):
            if start <= t <= end: weight = 1.
            elif ramp and start-ramp < t < start: weight = (t-(start-ramp))/ramp
            elif ramp and end < t < end+ramp: weight = (end+ramp-t)/ramp
            else: continue
            weight = weight*weight*(3-2*weight)
            choices.append((weight, i))
        if choices:
            weight, i = max(choices)
            target = position(pose)*(1-weight)+pins[i]*weight
            solved = solve_ik(rig.skeleton, pose, chain, target, contact_pose=pose, constraints=constraints)
            pose = solved.pose
            if weight == 1. and not solved.reachable:
                unreachable.append(dict(time=t, window=i, target=pins[i].tolist(), residual_m=solved.residual_m))
        poses.append(pose)
    rebuilt = clip_from_poses(rig, clip['id'], times, poses, fps=fps, loop=clip['loop'],
                              events=clip['events'], root_motion=clip['root_motion'], provenance=clip['provenance'])
    rebuilt['version'] = clip['version']
    rebuilt['interruptible'] = clip['interruptible']
    rebuilt['reduced_motion_pose'] = clip['reduced_motion_pose']
    validate_animation(rig, rebuilt)
    reports = []
    for i, (start, end) in enumerate(windows):
        points = [position(evaluate_animation(rig, rebuilt, t, _validated=True)['pose'])
                  for t in times if start <= t <= end]
        reports.append(dict(start=start, end=end, target=pins[i].tolist(),
                            max_drift_m=max(float(np.linalg.norm((p-pins[i])[[0, 2]])) for p in points),
                            max_pin_error_m=max(float(np.linalg.norm(p-pins[i])) for p in points),
                            min_height_m=min(float(p[1]) for p in points)))
    return dict(clip=rebuilt, windows=reports, unreachable=unreachable)
