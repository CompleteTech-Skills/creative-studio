"""Fixed-topology USDA point caches in canonical Y-up meters.

This is an intentionally closed ASCII profile, not a general USD parser. Times
are USD time codes (the caller chooses their rate). `decode_cache` requires
independently retained topology and SHA-256 identities keyed by every time.
Positions round to float32 before writing and hashing, including underflow
to signed zero. Hashes cover the canonical ASCII text of each ordered array.
Neither hashes nor topology authenticate an untrusted source by themselves.
"""
from __future__ import annotations

import hashlib
import math
import re
import struct

from model3d_contracts import LIMITS

MAX_BYTES = LIMITS['file_bytes']
MAX_VERTICES = LIMITS['vertices']
MAX_TRIANGLES = LIMITS['triangles']
MAX_FRAMES = 1024
SUBDIVISION = '    uniform token subdivisionScheme = "none"\n'
# Bound Python object overhead as well as the serialized file.
MAX_TOTAL_POINTS = min(MAX_BYTES // 64, LIMITS['memory_bytes'] // 256)
MAX_FLOAT32 = 3.4028234663852886e38
_POINT3F = struct.Struct(">3f")


def _number(value):
    if type(value) not in (int, float):
        raise ValueError('Expected a finite number')
    try:
        value = float(value)
    except (OverflowError, ValueError):
        raise ValueError('Expected a finite number') from None
    if not math.isfinite(value):
        raise ValueError('Expected a finite number')
    return value


def _parse_number(token):
    value = _number(float(token))
    if token != str(value):
        raise ValueError('Noncanonical number in cache')
    return value


def _time(value):
    result = _number(value)
    if type(value) is int and value != result:
        raise ValueError('Integer time code is not exactly representable')
    return result


def _point3f(vector):
    if any(abs(v) > MAX_FLOAT32 for v in vector):
        raise ValueError('Coordinate exceeds point3f range')
    return _POINT3F.unpack(_POINT3F.pack(*vector))


def _points(points):
    if not isinstance(points, (list, tuple)) or not 1 <= len(points) <= MAX_VERTICES:
        raise ValueError('Invalid vertex count')
    result = []
    for point in points:
        if not isinstance(point, (tuple, list)) or len(point) != 3:
            raise ValueError('Expected three coordinates')
        vector = tuple(_number(v) for v in point)
        result.append(_point3f(vector))
    return result


def _point_text(points):
    return ', '.join('(' + ', '.join(str(v) for v in point) + ')' for point in points)


def frame_hash(points):
    """Return the SHA-256 of the canonical ordered positions, in meters."""
    return hashlib.sha256(_point_text(_points(points)).encode('ascii')).hexdigest()


def _triangles(triangles, vertices):
    if not isinstance(triangles, (tuple, list)) or not 1 <= len(triangles) <= MAX_TRIANGLES:
        raise ValueError('Invalid triangle count')
    result = []
    for tri in triangles:
        if (not isinstance(tri, (tuple, list)) or len(tri) != 3 or
                any(type(i) is not int or i < 0 or i >= vertices for i in tri) or
                len(set(tri)) != 3):
            raise ValueError('Invalid triangle indices')
        result.append(tuple(tri))
    return result


def encode_cache(triangles, samples):
    """Encode ordered (time code, positions) samples to deterministic USDA bytes."""
    if not isinstance(samples, (tuple, list)) or not 1 <= len(samples) <= MAX_FRAMES:
        raise ValueError('Invalid frame count')
    first = _points(samples[0][1]) if isinstance(samples[0], (tuple, list)) and len(samples[0]) == 2 else None
    if first is None:
        raise ValueError('Invalid sample')
    if len(first) * len(samples) > MAX_TOTAL_POINTS:
        raise ValueError('Total point limit exceeded')
    topology = _triangles(triangles, len(first))
    output = bytearray()

    def append(line):
        encoded = line.encode('ascii')
        if len(output) + len(encoded) > MAX_BYTES:
            raise ValueError('Cache byte limit exceeded')
        output.extend(encoded)

    append('#usda 1.0\n(\n    upAxis = "Y"\n    metersPerUnit = 1\n)\n\ndef Mesh "Cache"\n{\n')
    append('    int[] faceVertexCounts = [' + ', '.join('3' for _ in topology) + ']\n')
    append('    int[] faceVertexIndices = [' + ', '.join(str(i) for tri in topology for i in tri) + ']\n')
    append(SUBDIVISION)
    append('    point3f[] points.timeSamples = {\n')
    previous = None
    for sample in samples:
        if not isinstance(sample, (list, tuple)) or len(sample) != 2:
            raise ValueError('Invalid sample')
        time = _time(sample[0])
        if previous is not None and time <= previous:
            raise ValueError('Times must be strictly increasing')
        points = _points(sample[1])
        if len(points) != len(first):
            raise ValueError('Vertex count changed')
        append('        ' + str(time) + ': [' + _point_text(points) + '],\n')
        previous = time
    append('    }\n}\n')
    return bytes(output)


def decode_cache(data, expected_triangles, expected_identities):
    """Read only this module's USDA profile, verifying every supplied identity."""
    if not isinstance(data, bytes) or len(data) > MAX_BYTES:
        raise ValueError('Invalid cache bytes or byte limit exceeded')
    if not isinstance(expected_identities, dict) or not 1 <= len(expected_identities) <= MAX_FRAMES:
        raise ValueError('Invalid expected identities')
    identities = {}
    for time, digest in expected_identities.items():
        time = _time(time)
        if time in identities or not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise ValueError('Invalid expected identity')
        identities[time] = digest
    # Exclude every other ASCII boundary recognized by str.splitlines before allocating lines.
    if re.search(rb'[\v\f\r\x1c-\x1e]', data):
        raise ValueError('Unsupported line separator')
    if data.count(b'\n') != len(identities) + 14:
        raise ValueError('Frame count mismatch')
    try:
        lines = data.decode('ascii').splitlines(keepends=True)
    except UnicodeDecodeError:
        raise ValueError('Cache must be ASCII') from None
    prefix = ['#usda 1.0\n', '(\n', '    upAxis = "Y"\n', '    metersPerUnit = 1\n', ')\n', '\n',
              'def Mesh "Cache"\n', '{\n']
    if (lines[:8] != prefix or lines[-2:] != ['    }\n', '}\n'] or
            lines[10:12] != [SUBDIVISION, '    point3f[] points.timeSamples = {\n']):
        raise ValueError('Unsupported USDA profile')
    # First parse samples with the closed grammar, counting before retaining values.
    number = r'-?(?:0|[1-9]\d*)(?:\.\d+)?(?:e[+-]?\d+)?'
    point = re.compile(r'\((' + number + r'), (' + number + r'), (' + number + r')\)')
    sample_header = re.compile(r'        (' + number + r'): \[')
    samples = []
    previous = None
    for line in lines[12:-2]:
        match = sample_header.match(line)
        if not match or not line.endswith('],\n'):
            raise ValueError('Invalid sample syntax')
        time = _parse_number(match.group(1))
        if previous is not None and time <= previous or time not in identities:
            raise ValueError('Unexpected or duplicate sample time')
        pos, end, points = match.end(), len(line) - 3, []
        while pos < end:
            m = point.match(line, pos)
            if (m is None or len(points) >= MAX_VERTICES or
                    len(samples) * (len(samples[0][1]) if samples else 0) + len(points) >= MAX_TOTAL_POINTS):
                raise ValueError('Invalid points or vertex limit exceeded')
            vector = tuple(_parse_number(v) for v in m.groups())
            if vector != _point3f(vector):
                raise ValueError('Noncanonical point3f coordinate')
            points.append(vector)
            pos = m.end()
            if pos < end:
                if line[pos:pos + 2] != ', ':
                    raise ValueError('Invalid point separator')
                pos += 2
                if pos == end:
                    raise ValueError('Trailing point separator')
        if not points or (samples and len(points) != len(samples[0][1])):
            raise ValueError('Vertex count changed')
        if frame_hash(points) != identities[time]:
            raise ValueError('Frame identity mismatch')
        samples.append((time, points))
        previous = time
    topology = _triangles(expected_triangles, len(samples[0][1]))
    counts = '    int[] faceVertexCounts = [' + ', '.join('3' for _ in topology) + ']\n'
    indices = '    int[] faceVertexIndices = [' + ', '.join(str(i) for tri in topology for i in tri) + ']\n'
    if lines[8] != counts or lines[9] != indices:
        raise ValueError('Topology does not match expected triangles')
    return topology, samples
