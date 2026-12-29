"""Convert sampled viseme weights to production shot-relative mouth cues.

Samples are already aligned to the supplied integer production FPS; this module
performs no audio analysis or resampling. Zero weights select the neutral drawing.
Positive ties select the lexicographically first viseme. Short winner runs are
absorbed into the preceding drawing, including at the end of the audio interval.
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
