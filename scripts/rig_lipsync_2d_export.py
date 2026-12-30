"""Convert sampled viseme weights to production shot-relative mouth cues.

Samples are already aligned to the supplied integer production FPS; this module
performs no audio analysis or resampling. Zero weights select the neutral drawing.
Positive ties select the lexicographically first viseme. Short winner runs are
absorbed into the preceding drawing, including at the end of the audio interval.
Eye swaps use an explicit open/closed drawing pair and a 0.5 blink threshold.
Threshold crossings begin candidate runs; runs shorter than the configured hold
are absorbed. The initial drawing covers any neutral gap, and a retained final
run extends through the last sampled frame without an extra endpoint key.
"""
import math
import re
from collections.abc import Mapping, Sequence
from numbers import Real


_ID = re.compile(r'^[a-z][a-z0-9_-]{0,63}$')


def export_mouth_cues(tracks, shape_mapping, neutral, fps, audio_start_frame, min_hold_frames):
    """Return contiguous half-open cue intervals covering exactly the samples.

    ``tracks`` maps viseme names to equally sized sequences of weights in [0, 1].
    ``shape_mapping`` maps each supplied viseme to a production drawing ID. A
    sustained change is placed at its first frame, except that the first cue
    must also reach the minimum hold; a change too short after that is absorbed.
    """
    if type(fps) is not int or not 1 <= fps <= 60:
        raise ValueError('fps must be an integer between 1 and 60')
    if type(audio_start_frame) is not int or audio_start_frame < 0:
        raise ValueError('audio_start_frame must be a nonnegative integer')
    if type(min_hold_frames) is not int or min_hold_frames < 2:
        raise ValueError('min_hold_frames must be an integer of at least 2')
    if not isinstance(neutral, str) or not _ID.fullmatch(neutral):
        raise ValueError('neutral must be a production drawing ID')
    if not isinstance(tracks, Mapping) or not tracks or not isinstance(shape_mapping, Mapping):
        raise ValueError('tracks and shape_mapping must be nonempty mappings')
    if any(not isinstance(k, str) or not k for k in tracks):
        raise ValueError('viseme names must be nonempty strings')
    for name, weights in tracks.items():
        if name not in shape_mapping or not isinstance(shape_mapping[name], str) or not _ID.fullmatch(shape_mapping[name]):
            raise ValueError('each viseme needs a production drawing mapping')
        if not isinstance(weights, Sequence) or isinstance(weights, (str, bytes)):
            raise ValueError('weights must be sequences')
        if any(isinstance(w, bool) or not isinstance(w, Real) or not math.isfinite(w) or not 0 <= w <= 1 for w in weights):
            raise ValueError('weights must be finite numbers in [0, 1]')
    lengths = {len(weights) for weights in tracks.values()}
    if len(lengths) != 1:
        raise ValueError('viseme tracks must have matching lengths')
    count = lengths.pop()
    if count < min_hold_frames or audio_start_frame + count > 18000:
        raise ValueError('audio interval must fit the shot and minimum hold')
    names = sorted(tracks)
    shapes = []
    for frame in range(count):
        winner = max(names, key=lambda name: tracks[name][frame])
        shapes.append(shape_mapping[winner] if tracks[winner][frame] > 0 else neutral)

    cues = []
    current, start = shapes[0], 0
    index = 0
    while index < count:
        end = index + 1
        while end < count and shapes[end] == shapes[index]:
            end += 1
        if shapes[index] != current:
            boundary = max(index, start + min_hold_frames)
            if end - boundary >= min_hold_frames:
                cues.append({'start_frame': audio_start_frame + start,
                             'end_frame': audio_start_frame + boundary, 'shape': current})
                current, start = shapes[index], boundary
        index = end
    cues.append({'start_frame': audio_start_frame + start,
                 'end_frame': audio_start_frame + count, 'shape': current})
    if len(cues) > 4096:
        raise ValueError('too many production mouth cues')
    return cues


def export_eye_cues(weights, *, open_drawing, closed_drawing, fps, start_frame,
                    min_hold_frames):
    """Return a step drawing track for explicitly mapped blink samples.

    ``weights`` contains one blink weight per integer production frame. A
    weight of at least 0.5 selects ``closed_drawing``; lower weights select
    ``open_drawing``. Each threshold crossing starts a candidate run. A run
    shorter than ``min_hold_frames`` is absorbed into the preceding drawing,
    including a short run at the end. The first drawing begins at
    ``start_frame`` and the final retained drawing lasts through the final
    sample; no key is emitted at the exclusive end frame. This track is
    independent of mouth timing and uses only the supplied drawing IDs, which
    lets callers explicitly map asymmetric eye artwork.
    """
    if type(fps) is not int or not 1 <= fps <= 60:
        raise ValueError('fps must be an integer between 1 and 60')
    if type(start_frame) is not int or start_frame < 0:
        raise ValueError('start_frame must be a nonnegative integer')
    if type(min_hold_frames) is not int or min_hold_frames < 2:
        raise ValueError('min_hold_frames must be an integer of at least 2')
    if (not isinstance(open_drawing, str) or not _ID.fullmatch(open_drawing) or
            not isinstance(closed_drawing, str) or not _ID.fullmatch(closed_drawing) or
            open_drawing == closed_drawing):
        raise ValueError('open and closed drawings must be distinct production drawing IDs')
    if not isinstance(weights, Sequence) or isinstance(weights, (str, bytes)):
        raise ValueError('weights must be a sequence')
    if any(isinstance(w, bool) or not isinstance(w, Real) or not math.isfinite(w)
           or not 0 <= w <= 1 for w in weights):
        raise ValueError('weights must be finite numbers in [0, 1]')
    count = len(weights)
    if count < min_hold_frames or start_frame + count > 18000:
        raise ValueError('eye interval must fit the shot and minimum hold')

    states = [weight >= 0.5 for weight in weights]
    runs = []
    begin = 0
    for index in range(1, count + 1):
        if index == count or states[index] != states[begin]:
            runs.append([begin, index, states[begin]])
            begin = index
    # Collapse short runs repeatedly because absorbing one can expose another
    # short run next to it. A terminal short run joins the preceding state.
    index = 0
    while len(runs) > 1 and index < len(runs):
        if runs[index][1] - runs[index][0] < min_hold_frames:
            if index == 0:
                runs[1][0] = runs[0][0]
                runs.pop(0)
            else:
                runs[index - 1][1] = runs[index][1]
                runs.pop(index)
                index = max(0, index - 1)
        else:
            index += 1
    keys = [{'frame': start_frame, 'value': closed_drawing if runs[0][2] else open_drawing}]
    for frame, _, closed in runs[1:]:
        drawing = closed_drawing if closed else open_drawing
        if drawing != keys[-1]['value']:
            keys.append({'frame': start_frame + frame, 'value': drawing})
    if len(keys) > 4096:
        raise ValueError('too many production eye drawing keys')
    return {'interpolation': 'step', 'keys': keys}
