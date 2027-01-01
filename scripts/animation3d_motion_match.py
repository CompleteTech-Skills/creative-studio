"""In-memory nearest-frame motion matching for native rig clips.

Features use world axes and meters: pelvis velocity, each foot position relative
 to the root and its relative velocity, then root displacement at 0.2 and 0.4 s.
Frames occur at i/fps through duration (no extrapolated partial last frame).
Samples clamp at clip ends, including loops; derivatives use a centered one-frame
window clipped to the interval, giving one-sided derivatives at the endpoints.
Contacts and constraints use the native animation evaluator's default behavior.
This index does not synthesize transitions or persist data.
"""
from dataclasses import dataclass
import math

import numpy as np
from rig_animation import evaluate_animation, validate_animation
from rig_skeleton import evaluate_fk


@dataclass(frozen=True)
class MotionMatch:
    clip_id: str
    frame_index: int
    blend_duration_s: float
    cost: float


class MotionIndex:
    """Index clips for one rig, with explicit pelvis and two ordered foot IDs.

    ``features`` are raw vectors; ``scales`` are population standard deviations
    (constant channels use 1). Queries use those same raw feature units. Ties
    are resolved by clip ID and frame index. The hard cap is 100,000 frames.
    """
    def __init__(self, rig, clips, *, pelvis, feet, max_frames=100000):
        if type(max_frames) is not int or not 1 <= max_frames <= 100000:
            raise ValueError('max_frames must be an integer between 1 and 100000')
        feet = tuple(feet)
        names = {b['id'] for b in rig.skeleton['bones']}
        if len(feet) != 2 or pelvis not in names or any(f not in names for f in feet):
            raise ValueError('pelvis and two feet must identify existing bones')
        clips = list(clips)
        if not clips or len({c['id'] for c in clips}) != len(clips):
            raise ValueError('clips must be nonempty and have unique IDs')
        counts = []
        for clip in clips:
            validate_animation(rig, clip)
            counts.append(math.floor(clip['duration'] * clip['fps'] + 1e-9) + 1)
        if sum(counts) > max_frames:
            raise ValueError('motion index frame budget exceeded')
        rows, identities = [], []
        root = rig.skeleton['root']
        for clip, count in sorted(zip(clips, counts), key=lambda pair: pair[0]['id']):
            duration, fps = clip['duration'], clip['fps']
            def positions(t):
                pose = evaluate_animation(rig, clip, min(duration, max(0., t)), _validated=True)['pose']
                world = evaluate_fk(rig.skeleton, pose)
                return tuple(world[name][:3, 3] for name in (root, pelvis, *feet))
            for frame in range(count):
                t = min(frame / fps, duration)
                before, after = max(0., t - 1 / fps), min(duration, t + 1 / fps)
                current = positions(t)
                previous, following = positions(before), positions(after)
                dt = after - before
                pelvis_velocity = (following[1] - previous[1]) / dt
                foot_features = []
                for i in (2, 3):
                    relative = current[i] - current[0]
                    velocity = ((following[i] - following[0]) - (previous[i] - previous[0])) / dt
                    foot_features.extend((relative, velocity))
                future = [positions(min(duration, t + offset))[0] - current[0] for offset in (.2, .4)]
                rows.append(np.concatenate([pelvis_velocity, *foot_features, *future]))
                identities.append((clip['id'], frame))
        self.identities = tuple(identities)
        self.features = np.asarray(rows, dtype=float)
        if not np.isfinite(self.features).all():
            raise ValueError('nonfinite motion features')
        self.scales = np.std(self.features, axis=0)
        self.scales[self.scales < 1e-12] = 1.

    def match(self, features, *, blend_duration_s=0.2):
        query = np.asarray(features, dtype=float)
        if query.shape != (21,) or not np.isfinite(query).all():
            raise ValueError('query must contain 21 finite features')
        if not math.isfinite(blend_duration_s) or blend_duration_s < 0:
            raise ValueError('blend duration must be finite and nonnegative')
        costs = np.sum(((self.features - query) / self.scales) ** 2, axis=1)
        index = min(range(len(costs)), key=lambda i: (costs[i], *self.identities[i]))
        clip_id, frame = self.identities[index]
        return MotionMatch(clip_id, frame, float(blend_duration_s), float(costs[index]))
