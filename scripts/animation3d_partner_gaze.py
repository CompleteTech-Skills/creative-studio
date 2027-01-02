"""Coordinate native rig gaze between independently moving scene actors."""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np

from rig_animation import evaluate_animation
from rig_errors import require
from rig_facial import gaze_at
from rig_math import transform_matrix
from rig_skeleton import evaluate_fk


def _scene_time(value):
    require(isinstance(value, (int, Fraction)) and not isinstance(value, bool) and value >= 0,
            'ANIMATION_TIME', 'Scene time must be a nonnegative exact integer or Fraction.')
    return value


def _interval(value):
    require(isinstance(value, (tuple, list)) and len(value) == 2,
            'ANIMATION_GAZE_INTERVAL', 'Gaze interval must contain start and end scene times.')
    start, end = map(_scene_time, value)
    require(start < end, 'ANIMATION_GAZE_INTERVAL', 'Gaze interval must have positive duration.')
    return start, end


def _actor_transform(value):
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        matrix = np.empty((0,))
    require(matrix.shape == (4, 4) and np.isfinite(matrix).all()
            and np.allclose(matrix[3], [0., 0., 0., 1.], rtol=0., atol=1e-10),
            'ANIMATION_ACTOR_TRANSFORM', 'Actor transform must be a finite affine 4x4 matrix.')
    linear = matrix[:3, :3]
    require(abs(float(np.linalg.det(linear))) > 1e-12,
            'ANIMATION_ACTOR_TRANSFORM', 'Actor transform must have an invertible spatial frame.')
    return matrix


def _sample(rig, clip, time):
    # Native rig playback takes float seconds. Keep caller scene time exact up to
    # this single, explicit engine boundary.
    native = rig.clips[clip] if isinstance(clip, str) else clip
    require(isinstance(native, dict) and 'duration' in native and time <= native['duration'],
            'RIG_ANIMATION_TIME', 'Scene time is beyond the native clip duration.')
    return evaluate_animation(rig, native, float(time))['pose']


def _target(rig, pose, reference):
    require(isinstance(reference, dict) and set(reference) == {'kind', 'id'}
            and reference.get('kind') in ('bone', 'socket')
            and isinstance(reference.get('id'), str) and reference['id'],
            'ANIMATION_GAZE_TARGET', 'Target must explicitly name a bone or socket.')
    world = evaluate_fk(rig.skeleton, pose)
    if reference['kind'] == 'bone':
        require(reference['id'] in world, 'ANIMATION_GAZE_TARGET',
                'Target bone is absent from the partner rig.', asset=reference['id'])
        return world[reference['id']][:3, 3].copy()
    sockets = rig.manifest.get('attachments', [])
    socket = next((item for item in sockets if item.get('id') == reference['id']), None)
    require(socket is not None, 'ANIMATION_GAZE_TARGET',
            'Target socket is absent from the partner rig.', asset=reference['id'])
    require(socket.get('bone') in world, 'ANIMATION_GAZE_TARGET',
            'Target socket owner bone is absent.', asset=reference['id'])
    return (world[socket['bone']] @ transform_matrix(socket['transform']))[:3, 3]


def _view_report(rig, pose, observer_transform, target_world, *, vergence=True):
    eyes = rig.manifest.get('facial', {}).get('eyes', [])
    require(bool(eyes), 'RIG_GAZE_UNAVAILABLE', 'This rig has no verified eye joints.')
    world = evaluate_fk(rig.skeleton, pose)
    rest = evaluate_fk(rig.skeleton)
    actor_world = _actor_transform(observer_transform)
    requested = np.asarray(target_world, dtype=np.float64)
    for eye in eyes:
        require(eye in world, 'RIG_GAZE_UNAVAILABLE', 'A configured eye joint is absent.', asset=eye)
    eye_positions = [actor_world @ world[eye] for eye in eyes]
    center_world = np.mean([eye[:3, 3] for eye in eye_positions], axis=0)
    errors = []
    for eye, eye_world in zip(eyes, eye_positions):
        aim_point = requested if vergence else eye_world[:3, 3] + requested - center_world
        delta = aim_point - eye_world[:3, 3]
        length = float(np.linalg.norm(delta))
        require(math.isfinite(length) and length > 1e-10, 'ANIMATION_GAZE_TARGET',
                'Gaze target coincides with an evaluated eye center.', asset=eye)
        desired = delta / length
        # gaze_at aims along the eye's rest-relative local +Z. Measure the
        # same axis after applying the evaluated pose and actor transform.
        local_forward = np.linalg.inv(rest[eye][:3, :3]) @ np.array([0., 0., 1.])
        actual = eye_world[:3, :3] @ local_forward
        actual /= np.linalg.norm(actual)
        errors.append(math.acos(float(np.clip(np.dot(actual, desired), -1., 1.))))
    # The worst eye is the conservative aggregate: both eyes must reach the point.
    error = max(errors)
    reachable = error <= 1e-4
    return dict(target_world=np.asarray(target_world).tolist(), viewing_error_rad=error,
                eye_viewing_error_rad=errors,
                reachable=reachable, status='reached' if reachable else 'outside-attainable-limits')


def _coordinate_sampled(observer_rig, observer_pose, partner_rig, partner_pose,
                        observer_transform, partner_transform, target_point, *, active,
                        head_follow, vergence):
    observer_transform = _actor_transform(observer_transform)
    partner_transform = _actor_transform(partner_transform)
    target_scene = partner_transform @ np.r_[target_point, 1.]
    target_local = np.linalg.inv(observer_transform) @ target_scene
    adjusted = (gaze_at(observer_rig, observer_pose, target_local[:3],
                        head_follow=head_follow, vergence=vergence)
                if active else observer_pose)
    report = _view_report(observer_rig, adjusted, observer_transform, target_scene[:3],
                          vergence=vergence) if active else dict(
        target_world=target_scene[:3].tolist(), viewing_error_rad=None,
        reachable=None, status='outside-interval')
    report['pose'] = adjusted
    return report


def coordinate_gaze(observer_rig, observer_clip, partner_rig, partner_clip,
                    observer_actor_transform, partner_actor_transform, target, *,
                    time, interval, head_follow=0., vergence=True):
    """Sample both native clips and aim the observer at a partner bone/socket."""
    time = _scene_time(time)
    start, end = _interval(interval)
    observer_pose = _sample(observer_rig, observer_clip, time)
    partner_pose = _sample(partner_rig, partner_clip, time)
    return _coordinate_sampled(observer_rig, observer_pose, partner_rig, partner_pose,
                               observer_actor_transform, partner_actor_transform,
                               _target(partner_rig, partner_pose, target),
                               active=start <= time < end, head_follow=head_follow,
                               vergence=vergence)


def coordinate_mutual_gaze(actor_a_rig, actor_a_clip, actor_b_rig, actor_b_clip,
                           actor_a_transform, actor_b_transform, actor_a_target, actor_b_target,
                           *, time, interval,
                           head_follow=0., vergence=True):
    """Coordinate both directions from shared, pre-adjustment native samples."""
    time = _scene_time(time)
    start, end = _interval(interval)
    pose_a = _sample(actor_a_rig, actor_a_clip, time)
    pose_b = _sample(actor_b_rig, actor_b_clip, time)
    active = start <= time < end
    # Resolve both points before either gaze solve can alter a participant.
    target_a = _target(actor_a_rig, pose_a, actor_a_target)
    target_b = _target(actor_b_rig, pose_b, actor_b_target)
    a = _coordinate_sampled(actor_a_rig, pose_a, actor_b_rig, pose_b,
                            actor_a_transform, actor_b_transform,
                            target_b,
                            active=active, head_follow=head_follow, vergence=vergence)
    b = _coordinate_sampled(actor_b_rig, pose_b, actor_a_rig, pose_a,
                            actor_b_transform, actor_a_transform,
                            target_a,
                            active=active, head_follow=head_follow, vergence=vergence)
    return {'a': a, 'b': b}
