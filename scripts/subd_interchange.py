"""Bounded text USDA interchange for a single Catmull-Clark control cage.

Only a stage with explicit units/up axis and one Mesh with the fields below is
supported. Crease sharpness is one nonnegative finite value per chain, in USD
units; no normalized-weight conversion, scene composition or evaluation occurs.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
import re

MAX_TEXT = 2 * 1024 * 1024
MAX_ITEMS = 100000
MAX_FLOAT32 = float.fromhex('0x1.fffffep+127')


@dataclass
class Cage:
    points: list
    face_counts: list
    face_indices: list
    crease_chains: list
    sharpnesses: list
    meters_per_unit: float = 1.0
    up_axis: str = 'Y'


def _number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate(cage):
    """Validate the cage and return the matching USDA axis literal."""
    if not isinstance(cage, Cage):
        raise ValueError('expected a Cage')
    if not _number(cage.meters_per_unit) or cage.meters_per_unit <= 0:
        raise ValueError('metersPerUnit must be finite and positive')
    for axis in ('Y', 'Z'):
        if axis == cage.up_axis:
            break
    else:
        raise ValueError('upAxis must be Y or Z')
    arrays = (cage.points, cage.face_counts, cage.face_indices, cage.crease_chains, cage.sharpnesses)
    if any(not isinstance(x, (list, tuple)) or len(x) > MAX_ITEMS for x in arrays):
        raise ValueError('invalid or oversized cage arrays')
    if not cage.points or not cage.face_counts:
        raise ValueError('cage needs points and faces')
    if any(not isinstance(p, (tuple, list)) or len(p) != 3 or
           any(not _number(v) or abs(v) > MAX_FLOAT32 for v in p) for p in cage.points):
        raise ValueError('points must have three finite float32 coordinates')
    if any(type(n) is not int or n < 3 for n in cage.face_counts) or sum(cage.face_counts) != len(cage.face_indices):
        raise ValueError('face counts do not match indices')
    if any(type(i) is not int or i < 0 or i >= len(cage.points) for i in cage.face_indices):
        raise ValueError('face index out of range')
    edges = {}
    incident = [[] for _ in cage.points]
    pos = 0
    for fi, count in enumerate(cage.face_counts):
        face = cage.face_indices[pos:pos + count]
        pos += count
        if len(set(face)) != len(face):
            raise ValueError('face must have distinct vertices')
        for a, b in zip(face, face[1:] + face[:1]):
            key = tuple(sorted((a, b)))
            edges.setdefault(key, []).append((fi, a, b))
            incident[a].append(fi)
    graph = [{} for _ in cage.points]
    boundary = [0] * len(cage.points)
    for (a, b), uses in edges.items():
        if len(uses) > 2:
            raise ValueError('edge has more than two incident faces')
        if len(uses) == 2:
            if uses[0][1:] != uses[1][1:][::-1]:
                raise ValueError('inconsistent face winding')
            x, y = uses[0][0], uses[1][0]
            for vertex in (a, b):
                graph[vertex].setdefault(x, []).append(y)
                graph[vertex].setdefault(y, []).append(x)
        else:
            boundary[a] += 1
            boundary[b] += 1
    for vertex, faces in enumerate(incident):
        if not faces:
            raise ValueError('unused vertex')
        if boundary[vertex] not in (0, 2):
            raise ValueError('nonmanifold vertex boundary')
        seen = {faces[0]}
        stack = [faces[0]]
        while stack:
            for neighbor in graph[vertex].get(stack.pop(), []):
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        if len(seen) != len(faces):
            raise ValueError('disconnected vertex fan')
    if len(cage.crease_chains) != len(cage.sharpnesses):
        raise ValueError('crease chains and sharpness counts differ')
    if any(not _number(s) or s < 0 or s > MAX_FLOAT32 for s in cage.sharpnesses):
        raise ValueError('crease sharpness must be finite, nonnegative and float32')
    total = 0
    crease_edges = set()
    for chain in cage.crease_chains:
        if not isinstance(chain, (list, tuple)) or len(chain) < 2:
            raise ValueError('crease chain must contain at least two indices')
        total += len(chain)
        if total > MAX_ITEMS:
            raise ValueError('crease indices exceed limit')
        if any(type(i) is not int or i < 0 or i >= len(cage.points) for i in chain):
            raise ValueError('crease index out of range')
        for a, b in zip(chain, chain[1:]):
            edge = tuple(sorted((a, b)))
            if edge not in edges:
                raise ValueError('crease chain must follow cage edges')
            if edge in crease_edges:
                raise ValueError('duplicate crease edge')
            crease_edges.add(edge)
    return axis


def write_usda(cage):
    """Return deterministic USDA text after validating topology and creases."""
    axis = _validate(cage)
    def nums(values):
        return ', '.join(str(v) for v in values)
    points = ', '.join('(' + nums(p) + ')' for p in cage.points)
    indices = [i for chain in cage.crease_chains for i in chain]
    text = (f'#usda 1.0\n(\n    metersPerUnit = {cage.meters_per_unit}\n'
            f'    upAxis = "{axis}"\n)\n\ndef Mesh "Cage"\n{{\n'
            f'    point3f[] points = [{points}]\n'
            f'    int[] faceVertexCounts = [{nums(cage.face_counts)}]\n'
            f'    int[] faceVertexIndices = [{nums(cage.face_indices)}]\n'
            '    uniform token subdivisionScheme = "catmullClark"\n'
            f'    int[] creaseIndices = [{nums(indices)}]\n'
            f'    int[] creaseLengths = [{nums(len(c) for c in cage.crease_chains)}]\n'
            f'    float[] creaseSharpnesses = [{nums(cage.sharpnesses)}]\n}}\n')
    if len(text.encode('utf-8')) > MAX_TEXT:
        raise ValueError('USDA text exceeds limit')
    return text


_TOKEN = re.compile(r'\s+|\#[^\n]*|"[A-Za-z_][A-Za-z_0-9]*"|'
                    r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|'
                    r'[A-Za-z_][A-Za-z_0-9]*|[][(){}=,]')


def read_usda(text):
    """Read the documented single-mesh subset; reject unsupported USDA syntax."""
    if not isinstance(text, str) or len(text) > MAX_TEXT or len(text.encode('utf-8')) > MAX_TEXT:
        raise ValueError('USDA text exceeds limit or is not text')
    if not text.startswith('#usda 1.0\n') and not text.startswith('#usda 1.0\r\n'):
        raise ValueError('expected #usda 1.0 header')
    tokens = []
    at = 0
    while at < len(text):
        match = _TOKEN.match(text, at)
        if not match:
            raise ValueError('unsupported USDA syntax at offset ' + str(at))
        value = match.group()
        if not value.isspace() and not value.startswith('#'):
            tokens.append(value)
        at = match.end()
    # MAX_TEXT bounds the token count as every token consumes at least one byte.
    pos = 0

    def take(expected=None):
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError('unexpected end of USDA')
        value = tokens[pos]
        pos += 1
        if expected is not None and value != expected:
            raise ValueError('unsupported USDA: expected ' + expected + ', got ' + value)
        return value

    def number(integer=False, sharpness=False):
        value = take()
        try:
            if integer:
                if not re.fullmatch(r'[+-]?\d+', value):
                    raise ValueError()
                return int(value)
            if sharpness and Decimal(value) < 0:
                raise ValueError('negative crease sharpness')
            return float(value)
        except (ValueError, InvalidOperation):
            raise ValueError('invalid USDA number: ' + value) from None

    def array(kind):
        take('[')
        result = []
        while pos < len(tokens) and tokens[pos] != ']':
            if len(result) >= MAX_ITEMS:
                raise ValueError('USDA array exceeds limit')
            if kind == 'point':
                take('(')
                item = [number(), take(','), number(), take(','), number()]
                take(')')
                result.append((item[0], item[2], item[4]))
            else:
                result.append(number(kind == 'int', sharpness=kind == 'sharpness'))
            if pos < len(tokens) and tokens[pos] != ']':
                take(',')
        take(']')
        return result

    take('(')
    metadata = {}
    while pos < len(tokens) and tokens[pos] != ')':
        key = take()
        if key not in ('metersPerUnit', 'upAxis') or key in metadata:
            raise ValueError('unsupported or duplicate stage metadata: ' + key)
        take('=')
        if key == 'metersPerUnit':
            metadata[key] = number()
        else:
            axis = take()
            if axis not in ('"Y"', '"Z"'):
                raise ValueError('upAxis must be a quoted Y or Z')
            metadata[key] = axis[1:-1]
    take(')')
    if set(metadata) != {'metersPerUnit', 'upAxis'}:
        raise ValueError('stage requires metersPerUnit and upAxis')
    take('def')
    take('Mesh')
    name = take()
    if not name.startswith('"'):
        raise ValueError('expected Mesh name')
    take('{')
    fields = {}
    types = {'points': ('point3f', 'point'), 'faceVertexCounts': ('int', 'int'),
             'faceVertexIndices': ('int', 'int'), 'creaseIndices': ('int', 'int'),
             'creaseLengths': ('int', 'int'), 'creaseSharpnesses': ('float', 'sharpness')}
    while pos < len(tokens) and tokens[pos] != '}':
        typ = take()
        if typ == 'uniform':
            take('token')
            key = take('subdivisionScheme')
            take('=')
            value = take()
            if value != '"catmullClark"':
                raise ValueError('unsupported subdivisionScheme')
        else:
            take('[')
            take(']')
            key = take()
            if key not in types or typ != types[key][0]:
                raise ValueError('unsupported Mesh field: ' + key)
            take('=')
            value = array(types[key][1])
        if key in fields:
            raise ValueError('duplicate Mesh field: ' + key)
        fields[key] = value
    take('}')
    if pos != len(tokens):
        raise ValueError('unsupported trailing USDA content')
    if not {'points', 'faceVertexCounts', 'faceVertexIndices', 'subdivisionScheme'} <= fields.keys():
        raise ValueError('missing required Mesh fields')
    crease_fields = {'creaseIndices', 'creaseLengths', 'creaseSharpnesses'}
    if crease_fields & fields.keys() and not crease_fields <= fields.keys():
        raise ValueError('incomplete crease fields')
    indices = fields.get('creaseIndices', [])
    lengths = fields.get('creaseLengths', [])
    sharpnesses = fields.get('creaseSharpnesses', [])
    if any(n < 2 for n in lengths) or sum(lengths) != len(indices) or len(lengths) != len(sharpnesses):
        raise ValueError('inconsistent crease lengths or sharpnesses')
    chains = []
    start = 0
    for length in lengths:
        chains.append(indices[start:start + length])
        start += length
    cage = Cage(fields['points'], fields['faceVertexCounts'], fields['faceVertexIndices'],
                chains, sharpnesses, metadata['metersPerUnit'], metadata['upAxis'])
    _validate(cage)
    return cage
