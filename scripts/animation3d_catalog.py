"""Sample a selected state-catalog recipe on a native rig at shot time.

This is a bounded, deterministic bridge over existing state mappings and
validated rig clips. It does not perform state transitions, blending, or render.
"""
from __future__ import annotations

from fractions import Fraction
from numbers import Integral

from rig_animation import evaluate_animation
from rig_errors import require
from rig_states import map_states
from state_catalog import load_library


def _fraction(value, label):
    """Accept exact rational inputs while avoiding binary-float ambiguity."""
    require(not isinstance(value, bool), 'RIG_CATALOG_TIME', f'{label} must be a nonnegative rational time.')
    if isinstance(value, Fraction):
        result = value
    elif isinstance(value, Integral):
        result = Fraction(int(value), 1)
    elif isinstance(value, str):
        try:
            result = Fraction(value)
        except (ValueError, ZeroDivisionError):
            result = None
    else:
        result = None
    require(result is not None and result >= 0, 'RIG_CATALOG_TIME',
            f'{label} must be a nonnegative rational time.')
    return result


def sample_catalog_recipe(rig, state, shot_time, *, recipes=None, approved_props=()):
    """Evaluate the selected catalog state's ordered clip recipe at exact time.

    ``shot_time`` is a Fraction, integer seconds, or a rational string such as
    ``"3/2"``. Internal clip boundaries belong to the following clip; the
    exact terminal time belongs to the final clip at its duration.
    """
    library = load_library()
    require(isinstance(state, str), 'RIG_CATALOG_STATE', 'Catalog state must be an identifier or alias.')
    canonical = library.resolve(state)
    requested = _fraction(shot_time, 'Shot time')
    mapped = map_states(rig, recipes=recipes, selected=[canonical], approved_props=approved_props)
    entry = mapped['mapping'][canonical]
    require(entry['status'] in ('supported', 'needs-review'), 'RIG_CATALOG_UNAVAILABLE',
            f'Catalog state {canonical!r} cannot be sampled: {entry["reason"]}', stage='animation3d-catalog')
    clip_ids = mapped['recipes'][canonical]['clips']
    clips = [rig.clips[clip_id] for clip_id in clip_ids]
    total = sum((Fraction(str(clip['duration'])) for clip in clips), Fraction(0))
    require(Fraction(0) <= requested <= total, 'RIG_CATALOG_TIME',
            'Shot time exceeds the bounded one-pass recipe duration.', stage='animation3d-catalog',
            expected=f'0..{total}', observed=str(requested))

    elapsed = Fraction(0)
    selected_clip = clips[-1]
    local_time = Fraction(str(selected_clip['duration']))
    for clip in clips:
        duration = Fraction(str(clip['duration']))
        if requested < elapsed + duration:
            selected_clip = clip
            local_time = requested - elapsed
            break
        if requested == elapsed + duration:
            elapsed += duration
            # Continue to next clip at an internal boundary. The terminal
            # endpoint remains the final clip's exact terminal sample.
            if elapsed == total:
                selected_clip = clip
                local_time = duration
                break
            continue
        elapsed += duration

    evaluated = evaluate_animation(rig, selected_clip, float(local_time))
    return {
        'pose': evaluated['pose'],
        'catalog': {'version': mapped['catalog_version'], 'sha256': mapped['catalog_sha256']},
        'state': {'requested': state, 'id': canonical},
        'clip': {'id': selected_clip['id'], 'recipe_clip_ids': list(clip_ids)},
        'shot_time': {'numerator': requested.numerator, 'denominator': requested.denominator},
        'local_time': {'numerator': local_time.numerator, 'denominator': local_time.denominator},
        'recipe_duration': {'numerator': total.numerator, 'denominator': total.denominator},
        'review': {'mapping_status': entry['status'], 'limitation': entry['reason'],
                   'semantic_review': 'Clip execution does not establish state-specific semantic suitability.'},
        'evidence_scope': 'one existing clip sampled through native rig animation evaluation; no transition or render',
    }
