"""Exact playback of ordered native shots pinned by a saved Editor3D project."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import os
import stat

import animation3d_time
from editor3d_adapters import verify_native_reference
from editor3d_contracts import MAX_DOCUMENT_BYTES
from editor3d_contracts import validate_contract, _error
from rig_errors import safe_path


def resolve_sequence(project, root):
    """Resolve every shot pin and return contiguous exact second intervals."""
    validate_contract(project)
    if project.get('kind') != 'editor3d-project':
        _error('KIND', 'Expected a saved Editor3D project.')
    editor_fps = animation3d_time.rate(project['frame_rate'])
    cursor = Fraction(0)
    sequence = []
    for reference in project['shots']:
        pair = (reference['owner'], reference['native_kind'])
        if pair != ('scene3d', 'scene3d-shot'):
            _error('SHOT_KIND', 'Only native Scene3D shots can be played.')
        verify_native_reference(reference, root)
        declared = reference['file']
        payload_path = safe_path(root, declared['path'], exists=True)
        fd = os.open(payload_path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
        try:
            observed = os.fstat(fd)
            if not stat.S_ISREG(observed.st_mode) or observed.st_size != declared['bytes'] or observed.st_size > MAX_DOCUMENT_BYTES:
                _error('BYTES', 'Native manifest byte count differs.')
            with os.fdopen(fd, 'rb', closefd=False) as stream:
                payload = stream.read(MAX_DOCUMENT_BYTES + 1)
        finally:
            os.close(fd)
        if len(payload) != declared['bytes'] or hashlib.sha256(payload).hexdigest() != declared['sha256']:
            _error('HASH', 'Native manifest bytes changed.')
        from rig_errors import decode_json
        document = decode_json(payload)
        duration = document['duration_frames']
        if type(duration) is not int or duration <= 0:
            _error('SHOT_DURATION', 'Native shot duration must be a positive frame count.')
        shot_fps = animation3d_time.rate(document['fps'])
        seconds = Fraction(duration, 1) / shot_fps
        camera_id = document['camera']
        sequence.append({'shot_id': reference['id'], 'reference': deepcopy(reference),
                         'document': document, 'camera_id': camera_id, 'fps': shot_fps,
                         'editor_fps': editor_fps, 'duration_frames': duration,
                         'start_seconds': cursor, 'end_seconds': cursor + seconds,
                         'editor_start_frame': cursor * editor_fps,
                         'editor_end_frame': (cursor + seconds) * editor_fps})
        cursor += seconds
    return sequence


def sample_sequence(sequence, editor_frame, fps=None):
    """Map editor frame position (int or animation3d_time position dict) to a shot.

    Returns None at and beyond the exact total sequence duration. Within a
    shot, local_position is mapped to that shot's own frame rate.
    """
    if fps is None:
        fps = sequence[0]['editor_fps'] if sequence else None
    if fps is None:
        return None
    if type(editor_frame) is int:
        editor_frame = {'frame': editor_frame}
    if type(fps) is Fraction:
        if not Fraction(1, 1000) <= fps <= 1000:
            _error('ANIMATION_RATE', 'Frame rate outside [0.001,1000].')
        editor_rate = fps
    else:
        editor_rate = animation3d_time.rate(fps)
    position = animation3d_time.frame_position(editor_frame) / editor_rate
    for shot in sequence:
        if shot['start_seconds'] <= position < shot['end_seconds']:
            local = position - shot['start_seconds']
            sample_frame = local * shot['fps']
            whole_frame = sample_frame.numerator // sample_frame.denominator
            tick_fraction = (sample_frame - whole_frame) * animation3d_time.TICKS_PER_FRAME
            # Retain an exact rational sample coordinate even when it cannot be
            # represented by the clock's integer microframe tick format.
            local_pos = {'frame': whole_frame, 'subframe_ticks': tick_fraction}
            return {'shot_id': shot['shot_id'], 'camera_id': shot['camera_id'],
                    'local_time': local, 'local_position': local_pos,
                    'local_sample_position': sample_frame,
                    'local_frame': whole_frame,
                    'local_subframe_ticks': tick_fraction}
    return None


def reorder_shots(project, order, expected_revision, root, current_revision=None):
    """Return a validated copy reordered after revision and native-pin checks."""
    validate_contract(project)
    revision = project['revision'] if current_revision is None else current_revision
    if (type(expected_revision) is not int or expected_revision != revision
            or expected_revision != project['revision']):
        _error('STALE', 'Project revision changed; reload before reordering shots.')
    refs = project['shots']
    if (not isinstance(order, (list, tuple)) or len(order) != len(refs)
            or any(type(i) is not int for i in order)
            or sorted(order) != list(range(len(refs)))):
        _error('PERMUTATION', 'Shot order must be a permutation of every shot index.')
    resolve_sequence(project, root)
    result = deepcopy(project)
    result['shots'] = [deepcopy(refs[i]) for i in order]
    validate_contract(result)
    return result
