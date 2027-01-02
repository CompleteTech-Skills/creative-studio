"""Random-access exact samples from an admitted Camera3D storyboard.

This module schedules references and time only. It does not evaluate cameras,
translate legacy 2D cameras, or render transition pixels.
"""
from fractions import Fraction

from animation3d_time import TICKS_PER_FRAME, frame_position, rate
from camera3d_contracts import load_registry


def _position(value):
    """Normalize an exact frame position using the shared million-tick clock."""
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise ValueError('camera3d sample frame must be an exact integer or Fraction')
    position = Fraction(value)
    if position < 0 or (position * TICKS_PER_FRAME).denominator != 1:
        raise ValueError('camera3d sample frame must be nonnegative and representable in million ticks')
    ticks = position * TICKS_PER_FRAME
    whole, subframe = divmod(ticks.numerator, TICKS_PER_FRAME)
    # frame_position provides the shared bounds and clock validation.
    return frame_position({'frame': whole, 'subframe_ticks': subframe})


def _key(reference):
    return (reference['kind'], reference['id'], reference['version'])


def sample_storyboard(root, registry, storyboard_ref, frame):
    """Return exact active shot timing and transition weights for ``frame``.

    ``storyboard_ref`` must be the exact registry pin, including path and hash.
    Frames use the storyboard's global frame clock; shot times are local.
    """
    documents = load_registry(root, registry)
    if (not isinstance(storyboard_ref, dict)
            or set(storyboard_ref) != {'id', 'version', 'path', 'sha256', 'kind'}
            or storyboard_ref.get('kind') != 'camera3d-storyboard'
            or storyboard_ref not in registry.get('resources', [])):
        raise ValueError('camera3d sampler requires an exact storyboard registry pin')
    storyboard = documents.get(_key(storyboard_ref))
    if storyboard is None or storyboard.get('kind') != 'camera3d-storyboard':
        raise ValueError('camera3d sampler storyboard pin is unresolved')

    position = _position(frame)
    if position >= storyboard['total_frames']:
        raise ValueError('camera3d sample frame lies outside the half-open storyboard')
    shots = []
    for reference in storyboard['shots']:
        shot_doc = documents.get(_key(reference))
        if shot_doc is None or shot_doc.get('kind') != 'camera3d-shot':
            raise ValueError('camera3d storyboard shot pin is unresolved')
        shot = shot_doc['shot']
        start = Fraction(shot['start_frame'])
        end = start + shot['duration_frames']
        if start <= position < end:
            shots.append((reference, shot_doc, start, end))
    if len(shots) > 2:
        raise ValueError('camera3d storyboard sample has an ambiguous triple overlap')
    if not shots:
        raise ValueError('camera3d storyboard sample has no active shot')

    transition_ref = None
    progress = None
    weights = [Fraction(1)] * len(shots)
    if len(shots) == 2:
        # Ordered storyboard references make the later shot the incoming input.
        outgoing_ref, outgoing_doc, outgoing_start, outgoing_end = shots[0]
        incoming_ref, incoming_doc, incoming_start, incoming_end = shots[1]
        incoming = incoming_doc['shot']
        transition_ref = incoming['transition']
        transition = documents.get(_key(transition_ref))
        if transition is None or transition.get('kind') != 'camera3d-transition':
            raise ValueError('camera3d transition pin is unresolved')
        overlap = outgoing_end - incoming_start
        if overlap <= 0 or transition['duration_frames'] != overlap:
            raise ValueError('camera3d active overlap disagrees with its transition pin')
        progress = (position - incoming_start) / overlap
        weights = [1 - progress, progress]

    result_shots = []
    for index, (reference, shot_doc, start, end) in enumerate(shots):
        shot = shot_doc['shot']
        local = position - start
        local_rate = rate(shot['fps'])
        # In a two-input overlap both entries identify the same transition.
        member_transition = transition_ref if len(shots) == 2 else None
        member_progress = progress if len(shots) == 2 else None
        result_shots.append({
            'reference': reference,
            'local_frame': local,
            'local_seconds': local / local_rate,
            'weight': weights[index],
            'transition': member_transition,
            'overlap_progress': member_progress,
            'legacy_2d': shot['render_mode'] == '2d',
        })
    return {
        'frame': position,
        'seconds': position / rate(storyboard['fps']),
        'shots': result_shots,
    }
