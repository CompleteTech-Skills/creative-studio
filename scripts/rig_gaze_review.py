"""Read-only measurements of eye aim in a final constrained rig pose."""
from __future__ import annotations

import math
import numpy as np

from rig_errors import require
from rig_skeleton import evaluate_fk
from rig_facial import gaze_at


def review_gaze(rig, pose: dict, target, *, head_follow=0., vergence=True) -> dict:
    """Evaluate and measure each represented eye's gaze at ``target``.

    ``target`` is a world-space position in meters. Gaze is authored on a
    copied pose by :func:`rig_facial.gaze_at`, including head follow, vergence
    and authored constraints. Eye forward follows its convention: local
    positive Z in the eye's rest frame.
    Distances are measured to the forward half-ray, so a target behind an eye
    has its closest approach at the eye origin.
    """
    point = np.asarray(target, dtype=float)
    require(point.shape == (3,) and np.isfinite(point).all(), 'RIG_GAZE',
            'Gaze review requires a finite world-space target.')
    eyes = list(rig.manifest.get('facial', {}).get('eyes', []))
    if not eyes:
        return {'anatomy_status': 'unavailable', 'eyes': {}}

    constrained_pose = gaze_at(rig, pose, point, head_follow=head_follow, vergence=vergence)
    rest = evaluate_fk(rig.skeleton)
    world = evaluate_fk(rig.skeleton, constrained_pose)
    measurements = {}
    for eye in eyes:
        origin = world[eye][:3, 3]
        # gaze_at authors a local axis whose rest-world image is canonical +Z.
        local_forward = np.linalg.solve(rest[eye][:3, :3], np.array([0., 0., 1.]))
        direction = world[eye][:3, :3] @ local_forward
        direction /= np.linalg.norm(direction)
        offset = point - origin
        distance = float(np.linalg.norm(offset))
        require(distance > 1e-12, 'RIG_GAZE',
                'Gaze target must not coincide with an eye origin.', asset=eye)
        projection = float(np.dot(offset, direction))
        aim = offset / distance
        angle = math.acos(float(np.clip(np.dot(direction, aim), -1., 1.)))
        behind = projection < 0.
        closest = distance if behind else float(np.linalg.norm(offset - projection * direction))
        measurements[eye] = {
            'available': True,
            'angular_error_radians': angle,
            'closest_approach_meters': closest,
            'target_behind': behind,
        }
    return {'anatomy_status': 'available', 'eyes': measurements}
