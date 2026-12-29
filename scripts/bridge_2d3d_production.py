"""Project evaluated world-space socket samples into production pixel edges.

This module only computes anchor data; it does not render or publish a cast.
"""
import math
from numbers import Real


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(value)


def project_socket_tracks(samples, framing, view, *, frame_count, fps, fixture):
    """Return step tracks and out-of-viewport anchors for an evaluated clip.

    Samples are ordered dictionaries with a zero-based integer ``frame`` and an
    ``anchors`` mapping of hand, grip, and/or head to world-space XYZ triples.
    Each frame must contain the same nonempty set of anchors. ``framing`` and
    ``view`` are the result and selected view from ``frame_turntable``. The fps
    mapping follows production's numerator/denominator convention. Track keys
    preserve fractional pixel-edge coordinates and align one-to-one with frames.
    Out-of-frame points are retained and identified, not clamped. A consumer
    must address them before using them as production image anchors.
    """
    if type(frame_count) is not int or not 1 <= frame_count <= 4096:
        raise ValueError('frame_count must be an integer from 1 to 4096')
    if (not isinstance(fps, dict) or set(fps) != {'numerator', 'denominator'}
            or type(fps['numerator']) is not int or type(fps['denominator']) is not int
            or not 1 <= fps['numerator'] <= 240000 or not 1 <= fps['denominator'] <= 10000
            or not fps['denominator'] <= fps['numerator'] <= 60 * fps['denominator']):
        raise ValueError('invalid production frame rate')
    if type(fixture) is not bool:
        raise ValueError('fixture must be a boolean')
    try:
        width, height = framing['cell_size']
        scale = framing['pixels_per_unit']
        matrix = view['world_to_camera']
        if (any(type(n) is not int or not 1 <= n <= 8192 for n in (width, height))
                or not _finite(scale) or scale <= 0 or len(matrix) != 4
                or any(len(row) != 4 or not all(_finite(x) for x in row) for row in matrix)
                or tuple(matrix[3]) != (0, 0, 0, 1)):
            raise ValueError('invalid framing')
        if len(samples) != frame_count:
            raise ValueError('samples must cover every frame')
        tracks = {}
        outside = []
        names = None
        for frame, sample in enumerate(samples):
            if type(sample['frame']) is not int or sample['frame'] != frame:
                raise ValueError('samples must be ordered by consecutive frame')
            anchors = sample['anchors']
            if not isinstance(anchors, dict) or not anchors or not set(anchors) <= {'hand', 'grip', 'head'}:
                raise ValueError('invalid socket anchors')
            if names is None:
                names = set(anchors)
                tracks = {name: {'interpolation': 'step', 'keys': []} for name in sorted(names)}
            if set(anchors) != names:
                raise ValueError('each frame must contain the same anchors')
            for name in sorted(names):
                position = anchors[name]
                if len(position) != 3 or not all(_finite(v) for v in position):
                    raise ValueError('socket position must be a finite XYZ triple')
                local = [sum(row[i] * position[i] for i in range(3)) + row[3] for row in matrix[:2]]
                point = [width / 2 + local[0] * scale, height / 2 - local[1] * scale]
                if not all(_finite(v) and abs(v) <= 100000 for v in point):
                    raise ValueError('projected point exceeds production point bounds')
                tracks[name]['keys'].append({'frame': frame, 'value': point})
                if not (0 <= point[0] <= width and 0 <= point[1] <= height):
                    outside.append({'frame': frame, 'anchor': name})
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError('invalid projection input') from error
    return {'fps': dict(fps), 'fixture': fixture, 'tracks': tracks, 'out_of_frame': outside}
