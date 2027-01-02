"""Stream canonical rig positions at the integer frame starts in a bridge profile.

The last frame start is before the end of its profile duration. Playback holds
that sampled pose until the next state (or repeat); this sampler does not add
an endpoint sample. At looping clip boundaries the animation evaluator applies
the clip's own loop policy.
"""
from __future__ import annotations

from collections.abc import Iterator

from bridge_2d3d_contracts import validate_request
from profile_spec import validate_profile
from rig_animation import evaluate_animation
from rig_skinning import evaluate_deformation


DEFAULT_MAX_SAMPLES = 100_000


def sample_rig_states(rig, request: dict, profile: dict, *, max_samples: int = DEFAULT_MAX_SAMPLES) -> Iterator[dict]:
    """Yield one state/frame record at a time, without retaining prior mesh arrays.

    Each record contains ``state``, ``clip``, zero-based ``index``, integer
    ``time_ms``, ``time_seconds``, and ``meshes`` (mesh ID to canonical
    positions). Validation and the complete sample-count bound happen before
    the first call to either evaluator.
    """
    if type(max_samples) is not int or max_samples < 1:
        raise ValueError('max_samples must be a positive integer')
    normalized = validate_profile(profile)
    # Check bindings against the loaded RigAsset inventory before evaluation.
    validate_request(request, normalized, set(rig.clips))
    total = sum(state['frames'] for state in normalized['states'])
    if total > max_samples:
        raise ValueError(f'profile requests {total} samples; limit is {max_samples}')

    for state in normalized['states']:
        state_id = state['id']
        clip_id = request['clips'][state_id]
        clip = rig.clips[clip_id]
        time_ms = 0
        for index, duration_ms in enumerate(state['durations']):
            time_seconds = time_ms / 1000.0
            evaluated = evaluate_animation(rig, clip, time_seconds, loop=bool(clip.get('loop', False)))
            deformed = evaluate_deformation(rig, evaluated['pose'])
            yield {'state': state_id, 'clip': clip_id, 'index': index,
                   'time_ms': time_ms, 'time_seconds': time_seconds,
                   'meshes': {mesh_id: value['positions'] for mesh_id, value in deformed.items()}}
            time_ms += duration_ms
