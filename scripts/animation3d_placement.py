"""Exact, stateless mapping from timeline positions to bound clip source time."""
from fractions import Fraction
import hashlib
import json

from animation3d_contracts import KINDS, validate_contract
from animation3d_time import at_seconds, frame_position, rate
from rig_errors import RigError, require


def _check_placement(placement):
    """Reuse the canonical layer validator for a standalone placement."""
    layer = dict(id=placement.get('layer_id'), name='placement validation', priority=0,
                 blend_mode='override', weight=1, muted=False, solo=False,
                 placements=[placement])
    validate_contract(dict(schema_version=1, kind=KINDS['layer'], value=layer))


def bind_placement(placement, clip_bytes):
    """Validate and bind a placement to exact UTF-8 JSON clip source bytes."""
    require(isinstance(clip_bytes, (bytes, bytearray)), 'ANIMATION_SOURCE',
            'Clip source must be exact bytes.', stage='animation3d')
    raw = bytes(clip_bytes)
    try:
        clip = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RigError('ANIMATION_SOURCE', 'Clip source is not valid UTF-8 JSON.', stage='animation3d') from exc
    require(isinstance(clip, dict) and clip.get('kind') == KINDS['clip'],
            'ANIMATION_SOURCE', 'Source bytes do not contain an animation clip.', stage='animation3d')
    _check_placement(placement)
    ref = placement['clip']
    require(ref['kind'] == 'clip' and all(ref[k] == clip.get(k) for k in ('id', 'version')),
            'ANIMATION_SOURCE', 'Placement clip identity or version differs from source.', stage='animation3d')
    require(ref['sha256'] == hashlib.sha256(raw).hexdigest(), 'ANIMATION_SOURCE',
            'Placement digest does not match exact source bytes.', stage='animation3d')
    require(type(clip.get('duration_frames')) is int and clip['duration_frames'] > 0,
            'ANIMATION_TIME', 'Clip duration must be positive.', stage='animation3d')
    require(isinstance(clip.get('fps'), dict), 'ANIMATION_RATE', 'Clip rate is missing.', stage='animation3d')
    clip_rate = rate(clip['fps'])
    lo, hi = placement.get('source_in_frame', 0), placement.get('source_out_frame', clip['duration_frames'])
    require(type(lo) is int and type(hi) is int and 0 <= lo < hi <= clip['duration_frames'],
            'ANIMATION_INTERVAL', 'Source trim must be inside the clip.', stage='animation3d')
    mode = placement.get('loop_override', 'inherit')
    if mode == 'inherit':
        mode = clip.get('loop_mode')
    require(mode in ('once', 'loop', 'ping_pong'), 'ANIMATION_TIMING_UNSUPPORTED',
            'Hold or unknown clip playback mode is unsupported.', stage='animation3d')
    require(placement.get('time_offset_frames', 0) == 0, 'ANIMATION_TIMING_UNSUPPORTED',
            'Nonzero placement time offsets are unsupported.', stage='animation3d')
    return dict(placement=placement, clip=clip, clip_rate=clip_rate,
                source_start=lo, source_end=hi, mode=mode)


def sample_clip_time(binding, requested_time, timeline_fps, *, terminal=False):
    """Return exact clip frame/ticks, or None when the placement is inactive.

    Playback intervals are half-open. `terminal=True` admits precisely the
    placement end boundary. Every result is computed from this seek alone.
    """
    require(type(terminal) is bool, 'ANIMATION_TIME', 'Terminal must be boolean.', stage='animation3d')
    placement = binding['placement']
    position = frame_position(requested_time)
    local_frames = position - placement['start_frame']
    duration = placement['duration_frames']
    if not placement.get('enabled', True) or local_frames < 0 or local_frames > duration:
        return None
    at_end = local_frames == duration
    if at_end and not terminal:
        return None
    timeline_rate = rate(timeline_fps)
    playback = placement['playback_rate']
    playback_rate = rate(playback)
    elapsed_clip_frames = local_frames / timeline_rate * playback_rate * binding['clip_rate']
    lo, hi = Fraction(binding['source_start']), Fraction(binding['source_end'])
    span = hi - lo
    reverse = placement.get('reverse', False)
    if binding['mode'] == 'once':
        offset = min(elapsed_clip_frames, span)
        source_position = hi - 1 - offset if reverse else lo + offset
        if elapsed_clip_frames >= span:
            source_position = lo if reverse else hi
    elif binding['mode'] == 'loop':
        offset = elapsed_clip_frames % span
        source_position = hi - 1 - offset if reverse else lo + offset
    else:
        # Reflect at each trim endpoint; modulo makes arbitrary seeks constant-time.
        span_steps = span - 1
        if span_steps == 0:
            offset = Fraction(0)
        else:
            phase = elapsed_clip_frames % (2 * span_steps)
            offset = phase if phase <= span_steps else 2 * span_steps - phase
        source_position = hi - 1 - offset if reverse else lo + offset
    if at_end and binding['mode'] == 'once':
        source_position = lo if reverse else hi
    return at_seconds(source_position / binding['clip_rate'], binding['clip']['fps'])


def sample_placement(placement, clip, source_bytes, timeline_time, timeline_fps, *, terminal=False):
    """Bind exact source bytes and evaluate one requested timeline position."""
    require(isinstance(clip, dict), 'ANIMATION_SOURCE', 'Clip must be a decoded document.', stage='animation3d')
    binding = bind_placement(placement, source_bytes)
    require(clip == binding['clip'], 'ANIMATION_SOURCE',
            'Decoded clip differs from bound source bytes.', stage='animation3d')
    return sample_clip_time(binding, timeline_time, timeline_fps, terminal=terminal)
