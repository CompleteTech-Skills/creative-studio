"""Compress a standalone Model3D GLB with glTF Transform, and publish it only if it still fits.

The external tool is optional and its result is never trusted. Every triangle of
the compressed file must match one source triangle, and the largest vertex move,
in world meters, must stay within the tolerance. The file must also be smaller and
pass the Khronos validator. The source is never changed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.metadata
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

from atomic_publish import _rename_no_replace
from model3d_contracts import IDENTIFIER_PATTERN, LIMITS, schemas as model3d_schemas
from rig_contracts import DEFAULT_LIMITS, arr, obj, ref
from rig_errors import RigError, decode_json, finite_json, open_payload, require

VERSION = '1.0.0'
KIND = 'hatch-model3d-compression'
SCHEMA = 'model3d-compression.schema.json'
QUANTIZATION = 'KHR_mesh_quantization'
# Extensions each profile must add; an output without them was not compressed as asked.
PROFILES = {'quantize': [QUANTIZATION], 'meshopt': ['EXT_meshopt_compression', QUANTIZATION],
            'draco': ['KHR_draco_mesh_compression']}
TOLERANCE_M = .001
POSITION_BITS = 14
MINIMUM_BITS, MAXIMUM_BITS = 8, 16
MAXIMUM_PAIRS = 200_000_000
MODEL, MANIFEST = 'model.glb', 'manifest.json'


def _check(condition, code, message, **details):
    require(condition, 'MODEL3D_COMPRESS_' + code, message, stage='model3d-compress', **details)


def schemas():
    """Fresh Draft 2020-12 schema; reading it loads no numeric package."""
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = obj({name: deepcopy(file[name]) for name in ('path', 'sha256', 'bytes')})
    count = dict(type='integer', minimum=0)
    fields = dict(
        schema_version={'const': 1}, kind={'const': KIND}, profile={'enum': list(PROFILES)},
        position_bits=dict(type='integer', minimum=MINIMUM_BITS, maximum=MAXIMUM_BITS),
        tool=obj(dict(name={'const': 'gltf-transform'}, version={'anyOf': [
            dict(type='string', pattern=r'^[0-9]+\.[0-9]+\.[0-9]+[0-9A-Za-z.+-]{0,64}(?![\s\S])'), dict(type='null')]})),
        source=obj(dict(sha256=file['properties']['sha256'], bytes=file['properties']['bytes'])),
        output=ref('file'),
        extensions_required=arr({'enum': sorted({name for names in PROFILES.values() for name in names})}, 1, 2),
        mesh_instances=dict(count, minimum=1), triangles=dict(count, minimum=1, maximum=LIMITS['triangles']),
        source_vertices=dict(count, minimum=1, maximum=LIMITS['vertices']),
        output_vertices=dict(count, minimum=1, maximum=LIMITS['vertices']),
        collapsed_triangles=dict(count, maximum=LIMITS['triangles']),
        tolerance_m=dict(type='number', exclusiveMinimum=0, maximum=1e9),
        max_position_error_m=dict(type='number', minimum=0, maximum=1e9),
        validator=obj(dict(name={'const': 'khronos-gltf-validator'}, errors={'const': 0}, warnings=count)))
    extension = obj(dict(namespace=dict(type='string', pattern=IDENTIFIER_PATTERN), payload=ref('file')))
    return {SCHEMA: {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch Model3D compression v1',
        'description': 'Structural validation only; runtime checks consistency. It does not reopen the files.',
        '$defs': {'file': file}, **obj(dict(fields, extensions=arr(extension, 0, 32)), list(fields))}}


def validate_record(value):
    """Check one compression record's shape and consistency; never read files."""
    finite_json(value)
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise _missing_dependency() from exc
    # Name the place, not the content: a record can hold text its reader never chose.
    error = next(Draft202012Validator(schemas()[SCHEMA]).iter_errors(value), None)
    _check(error is None, 'SCHEMA', 'Compression record does not match its schema.',
           observed=error and dict(rule=error.validator, depth=len(error.absolute_path)))
    _check(value['max_position_error_m'] <= value['tolerance_m'] and value['output']['bytes'] < value['source']['bytes']
           and value['collapsed_triangles'] <= value['triangles']
           and value['extensions_required'] == PROFILES[value['profile']],
           'RECORD', 'Compression record contradicts itself.')
    return value


def _missing_dependency():
    return RigError('MODEL3D_DEPENDENCY', 'Install requirements-rig.txt to compress models.', stage='model3d-compress')


@contextmanager
def _guard(code, message, correction):
    """Report a malformed document by code only; reader messages can quote its keys or a local path."""
    try:
        yield
    except (RigError, OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError,
            RuntimeError, MemoryError, struct.error) as exc:
        observed = exc.report['code'] if isinstance(exc, RigError) else type(exc).__name__
        raise RigError('MODEL3D_COMPRESS_' + code, message, stage='model3d-compress', observed=observed,
                       correction=correction) from None


def find_tool(executable=None):
    """Return the command for an explicit file, HATCH_GLTF_TRANSFORM, or gltf-transform on PATH."""
    value = executable or os.environ.get('HATCH_GLTF_TRANSFORM') or shutil.which('gltf-transform')
    try:
        found = bool(value) and Path(value).is_file()
    except (OSError, ValueError):
        found = False
    node = shutil.which('node') if found and Path(value).suffix.lower() in ('.js', '.cjs', '.mjs') else ''
    _check(found and node is not None, 'TOOL_MISSING', 'glTF Transform is not available.',
           correction='Install @gltf-transform/cli and Node, then set HATCH_GLTF_TRANSFORM or --gltf-transform to its file.')
    command = str(Path(value).absolute())
    return [node, command] if node else [command]


def _run(command, root, timeout):
    """Run the tool inside root, where every file has a generated name; return its bounded log."""
    log = root / 'tool.log'
    try:
        # A file, not a pipe: a grandchild holding a pipe could outlive the deadline.
        with log.open('wb') as stream:
            result = subprocess.run(command, cwd=root, stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        raise RigError('MODEL3D_COMPRESS_TIMEOUT', 'glTF Transform exceeded the configured deadline.',
                       stage='model3d-compress', expected=timeout, retryable=True) from None
    except OSError:
        raise RigError('MODEL3D_COMPRESS_TOOL_MISSING', 'glTF Transform could not be started.',
                       stage='model3d-compress') from None
    _check(result.returncode == 0, 'TOOL_FAILED', 'glTF Transform reported a failure.', observed=result.returncode)
    with log.open('rb') as stream:
        return stream.read(4096).decode('utf-8', 'replace')


def _textures(document, material):
    """Return {location: image digest} for every texture a material uses."""
    result = {}

    def visit(value, location):
        for key, child in value.items():
            if isinstance(child, dict):
                if key.endswith('Texture'):
                    image = document.json['images'][document.json['textures'][child['index']]['source']]
                    if 'uri' in image:
                        payload = document.uri(image['uri'])
                    else:
                        buffer, start, length, _ = document.view(image['bufferView'])
                        payload = buffer[start:start + length]
                    result[location + key] = hashlib.sha256(payload).hexdigest()
                else:
                    visit(child, location + key + '/')

    visit(material, '')
    return result


def _meshes(document):
    """Read placed triangle positions, one entry per mesh in file order, within the limits."""
    import numpy as np
    from rig_gltf import _index, scene_graph

    body, limits = document.json, document.limits
    accessors, meshes, nodes = body['accessors'], body['meshes'], body['nodes']
    require(len(body.get('scenes', [])) == 1, 'MODEL3D_SCENE', 'Expected exactly one scene.')
    _, world, order = scene_graph(document)
    worlds = [[] for _ in meshes]
    for node in order:
        if 'mesh' in nodes[node]:
            worlds[_index(nodes[node]['mesh'], len(meshes), 'mesh')].append(world[node])
    # A mesh outside the scene would be compressed but never measured.
    require(all(worlds), 'MODEL3D_UNPLACED', 'Every mesh must be placed in the scene.')
    vertices = triangles = 0
    for mesh, instances in zip(meshes, worlds):
        for primitive in mesh['primitives']:
            require(primitive.get('mode', 4) == 4, 'RIG_PRIMITIVE_MODE', 'Only triangles can be measured.')
            count = accessors[_index(primitive['attributes']['POSITION'], len(accessors), 'position')]['count']
            corners = (accessors[_index(primitive['indices'], len(accessors), 'index')]['count']
                       if 'indices' in primitive else count)
            require(type(count) is int and type(corners) is int and count > 0 and corners > 0 and corners % 3 == 0,
                    'RIG_TRIANGLES', 'Triangle counts must be positive multiples of three.')
            vertices += count * len(instances)
            triangles += corners // 3 * len(instances)
            require(vertices <= limits['vertices'], 'RIG_LIMIT_VERTICES', 'Too many vertices.')
            require(triangles <= limits['triangles'], 'RIG_LIMIT_TRIANGLES', 'Too many triangles.')
    result = []
    for mesh, instances in zip(meshes, worlds):
        primitives = []
        for primitive in mesh['primitives']:
            positions = document.accessor(primitive['attributes']['POSITION']).astype(np.float64) + 0.
            require(positions.shape[1] == 3, 'RIG_GLTF_ACCESSOR', 'Positions must be VEC3.')
            indices = np.arange(len(positions))
            if 'indices' in primitive:
                accessor = accessors[primitive['indices']]
                require(accessor['type'] == 'SCALAR' and accessor['componentType'] in (5121, 5123, 5125)
                        and not accessor.get('normalized'), 'RIG_GLTF_ACCESSOR', 'Indices must be unsigned scalars.')
                indices = document.accessor(primitive['indices']).ravel().astype(np.int64)
                require(indices.max() < len(positions), 'RIG_TRIANGLES', 'Triangle index is out of range.')
            material = body['materials'][primitive['material']] if 'material' in primitive else {}
            # Exactly equal positions are one point, so a tool may split or merge vertices freely.
            used, corners = np.unique(indices, return_inverse=True)
            points, merged = np.unique(positions[used], axis=0, return_inverse=True)
            corners = merged.ravel()[corners.ravel()]
            primitives.append(dict(points=points, triangles=corners.reshape(-1, 3), vertices=len(positions),
                                   look=(sorted(primitive['attributes']), material.get('name'),
                                         _textures(document, material))))
        corners = np.concatenate([item['points'] for item in primitives])
        result.append(dict(worlds=np.array(instances), primitives=primitives,
                           minimum=corners.min(axis=0), extent=float(np.ptp(corners, axis=0).max())))
    return result


def _neighbors(points, targets, radius):
    """Yield blocks of (point, target, squared distance) that hold every pair within radius.

    A uniform grid of cells 2 * radius wide: each search ball touches at most eight.
    """
    import numpy as np

    size, origin = 2 * radius, points.min(axis=0) - 2 * radius

    def key(cells):
        return cells[:, 0] << 42 | cells[:, 1] << 21 | cells[:, 2]

    keys = key(((targets - origin) // size).astype(np.int64))
    order = np.argsort(keys, kind='stable')
    keys = keys[order]
    base = ((points - radius - origin) // size).astype(np.int64)
    for offset in product((0, 1), repeat=3):
        cells = key(base + np.array(offset))
        first = np.searchsorted(keys, cells, 'left')
        ends = np.cumsum(np.searchsorted(keys, cells, 'right') - first)
        # Quantized positions share a cell only a few times over; anything denser is not worth the time.
        require(ends[-1] <= MAXIMUM_PAIRS, 'MODEL3D_DENSE', 'Too many positions within one step.')
        low = 0
        while low < len(points):
            done = ends[low - 1] if low else 0
            high = max(low + 1, int(np.searchsorted(ends, done + 2_000_000, 'right')))
            widths = np.diff(ends[low:high], prepend=done)
            owner = np.repeat(np.arange(low, high), widths)
            candidate = order[np.arange(len(owner)) + np.repeat(first[low:high] - ends[low:high] + widths + done, widths)]
            yield owner, candidate, ((points[owner] - targets[candidate]) ** 2).sum(axis=1)
            low = high


def _nearest(points, targets, radius):
    """Return the nearest target of every point, or None if any has none within radius."""
    import numpy as np

    # A target far from every point has no counterpart, and would overflow the packed cell key.
    if (targets < points.min(axis=0) - radius).any() or (targets > points.max(axis=0) + radius).any():
        return None
    best, found = np.full(len(points), np.inf), np.full(len(points), -1)
    for owner, candidate, distance in _neighbors(points, targets, radius):
        ranked = np.lexsort((distance, owner))
        chosen, index = np.unique(owner[ranked], return_index=True)
        winner = ranked[index]
        better = distance[winner] < best[chosen]
        best[chosen[better]], found[chosen[better]] = distance[winner[better]], candidate[winner[better]]
    return found if (best <= radius * radius).all() else None


def _triangle_keys(triangles):
    """Return one winding-preserving number per triangle, or -1 where two corners coincide."""
    import numpy as np

    first = triangles.argmin(axis=1)[:, None]
    a, b, c = np.take_along_axis(triangles, (first + np.arange(3)) % 3, axis=1).T
    # Point numbers stay below 2 ** 20 because the vertex limit does.
    return np.where((triangles == np.roll(triangles, 1, axis=1)).any(axis=1), -1, a << 40 | b << 20 | c)


def _covered(triangles, others, radius):
    """Check that each triangle has another whose corners, in the same winding, all lie within radius."""
    import numpy as np

    if not len(triangles) or not len(others):
        return not len(triangles)
    found = np.zeros(len(triangles), dtype=bool)
    # Centroids are no further apart than the worst corner.
    for owner, candidate, _ in _neighbors(triangles.mean(axis=1), others.mean(axis=1), radius):
        for turn in range(3):
            distance = ((triangles[owner] - np.roll(others[candidate], turn, axis=1)) ** 2).sum(axis=2).max(axis=1)
            found[owner[distance <= radius * radius]] = True
    return found.all()


def _lost_triangles(old, new, moved, nearest, radius):
    """Return how many triangles quantization collapsed, or None if the surfaces differ otherwise."""
    import numpy as np

    expected, actual = _triangle_keys(nearest[old['triangles']]), _triangle_keys(new['triangles'])
    missing, extra = ((mine >= 0) & ~np.isin(mine, theirs) for mine, theirs in ((expected, actual), (actual, expected)))
    before, after = old['points'][old['triangles']], moved[new['triangles']]
    # Corners this close can round to one point, and an encoder may then drop the triangle.
    edges = np.sqrt(((before - np.roll(before, 1, axis=1)) ** 2).sum(axis=2).min(axis=1))
    short = (_triangle_keys(old['triangles']) >= 0) & (edges <= 2 * radius)
    lost = int((_triangle_keys(old['triangles']) >= 0).sum() - (actual >= 0).sum())
    if not 0 <= lost <= short.sum():
        return None
    # Features finer than a grid step can round to a neighbor's point; those are compared by distance.
    if not (_covered(before[missing & ~short], after[extra | (actual < 0)], radius)
            and _covered(after[extra], before[missing | (expected < 0)], radius)):
        return None
    return lost


def _pair_instances(source, output):
    """Match placements by where each puts the mesh's own bounding cube."""
    import numpy as np

    def cube(mesh, linear):
        corners = mesh['minimum'] + np.vstack([np.zeros(3), np.eye(3) * mesh['extent']])
        return (corners @ linear[:, :3, :3].transpose(0, 2, 1) + linear[:, None, :3, 3]).reshape(len(linear), -1)

    before, after = cube(source, source['worlds']), cube(output, output['worlds'])
    free, pairs = np.ones(len(after), dtype=bool), []
    for item in before:
        distance = np.where(free, np.abs(after - item).max(axis=1), np.inf)
        pairs.append(int(distance.argmin()))
        free[pairs[-1]] = False
    return pairs


def _measure(source, output, bits):
    """Return (largest vertex move in meters, collapsed triangles), or None if the meshes differ."""
    import numpy as np

    if len(source) != len(output):
        return None
    worst, collapsed = 0., 0
    for before, after in zip(source, output):
        if len(before['worlds']) != len(after['worlds']) or len(before['primitives']) != len(after['primitives']):
            return None
        pairs = _pair_instances(before, after)
        # Quantization can move the mesh's own origin and scale into its node, so compare in source units.
        change = np.linalg.solve(before['worlds'][0], after['worlds'][pairs[0]])
        # Each axis rounds to the chosen precision and again to 16-bit storage, plus float32 noise.
        largest = np.abs(before['minimum']).max() + before['extent']
        steps = 1 / (2 ** bits - 2) + 1 / (2 ** 16 - 2)
        radius = math.sqrt(3) / 2 * steps * before['extent'] + 4 * np.finfo(np.float32).eps * largest
        for old, new in zip(before['primitives'], after['primitives']):
            if old['look'] != new['look']:
                return None
            moved = new['points'] @ change[:3, :3].T + change[:3, 3]
            nearest = _nearest(old['points'], moved, radius)
            lost = None if nearest is None else _lost_triangles(old, new, moved, nearest, radius)
            if lost is None:
                return None
            collapsed += lost * len(pairs)
            for world, index in zip(before['worlds'], pairs):
                target = after['worlds'][index]
                difference = (old['points'] @ world[:3, :3].T + world[:3, 3]
                              - new['points'][nearest] @ target[:3, :3].T - target[:3, 3])
                worst = max(worst, float(np.sqrt((difference ** 2).sum(axis=1).max())))
    return worst, collapsed


def _read_source(path, limits):
    """Capture the GLB once; return its bytes and measured meshes."""
    from rig_gltf import MATERIAL_EXTENSIONS, read_gltf

    path = Path(path)
    require(path.suffix.lower() == '.glb', 'RIG_FORMAT', 'Expected a GLB.')
    path = path.parent.resolve() / path.name
    with open_payload(path.parent, path.name) as (stream, info):
        require(info.st_size <= limits['source_bytes'], 'RIG_LIMIT_SOURCE', 'Source is too large.')
        payload = stream.read(info.st_size + 1)

    def reader(target, maximum):
        require(target == path, 'RIG_GLTF_URI', 'A standalone GLB embeds every buffer and image.')
        return payload

    document = read_gltf(path, limits, source_reader=reader)
    body = document.json
    require(not set(body.get('extensionsUsed', [])) - MATERIAL_EXTENSIONS, 'MODEL3D_EXTENSION',
            'Unsupported or already compressed.')
    require(not body.get('skins') and not body.get('animations')
            and not any(primitive.get('targets') for mesh in body['meshes'] for primitive in mesh['primitives']),
            'MODEL3D_RIGGED', 'Skins, animations and morph targets cannot be measured here.')
    meshes = _meshes(document)
    require(all(mesh['extent'] > 0 for mesh in meshes), 'MODEL3D_EXTENT', 'A mesh has no size.')
    return payload, meshes


def _read_output(path, limits):
    from rig_gltf import read_gltf
    return _meshes(read_gltf(path, limits, codecs={QUANTIZATION}))


def _required_extensions(payload):
    """Read extensionsRequired from a GLB header without needing its buffers."""
    magic, version, length, size, kind = struct.unpack_from('<4sIIII', payload)
    require(magic == b'glTF' and version == 2 and length == len(payload) and kind == 0x4E4F534A,
            'RIG_GLB_HEADER', 'Invalid GLB.')
    return decode_json(payload[20:20 + size])['extensionsRequired']


def compress(path, destination, *, profile='quantize', tolerance_m=TOLERANCE_M, position_bits=POSITION_BITS,
             executable=None, limits=None):
    """Publish a new directory with the compressed ``model.glb`` and its ``manifest.json``.

    Nothing is published unless every check passes. Returns the manifest.
    """
    _check(isinstance(profile, str) and profile in PROFILES, 'PROFILE', 'Choose a known profile.',
           expected=list(PROFILES))
    _check(type(tolerance_m) in (int, float) and math.isfinite(tolerance_m) and 0 < tolerance_m <= 1e9,
           'TOLERANCE_VALUE', 'The tolerance must be a positive number of meters.')
    _check(type(position_bits) is int and MINIMUM_BITS <= position_bits <= MAXIMUM_BITS, 'POSITION_BITS',
           'Position precision is out of range.', expected=[MINIMUM_BITS, MAXIMUM_BITS])
    try:
        import jsonschema  # noqa: F401  Needed for the record; find out before the work, not after.
        import numpy  # noqa: F401
    except ImportError as exc:
        raise _missing_dependency() from exc
    from rig_load_limits import effective_limits
    limits = effective_limits(DEFAULT_LIMITS, limits)
    command = find_tool(executable)
    with _guard('DESTINATION', 'The destination needs an existing parent directory.', 'Choose another destination.'):
        # The exclusive rename is a C call, which would silently stop at a null character.
        require('\0' not in os.fspath(destination), 'MODEL3D_DESTINATION', 'Null character in the path.')
        destination = Path(destination).absolute()
        destination = destination.parent.resolve(strict=True) / destination.name
        require(destination.parent.is_dir(), 'MODEL3D_DESTINATION', 'Parent is not a directory.')
        exists = os.path.lexists(destination)
    _check(not exists, 'EXISTS', 'The destination must not exist.')
    with _guard('SOURCE', 'The source is not a supported standalone GLB.',
                'Use one unrigged, uncompressed GLB with embedded buffers, one scene and every mesh placed in it.'):
        payload, source = _read_source(path, limits)
    with _guard_io(), tempfile.TemporaryDirectory(prefix='hatch-model3d-compress-', ignore_cleanup_errors=True) as temporary:
        root = Path(temporary)
        (root / 'source.glb').write_bytes(payload)
        timeout = limits['timeout_seconds']
        version = re.search(r'(?m)^\s*(\d+\.\d+\.\d+[0-9A-Za-z.+-]{0,64})\s*$', _run([*command, '--version'], root, timeout))
        _run([*command, profile, 'source.glb', 'output.glb', '--quantize-position', str(position_bits)], root, timeout)
        output = root / 'output.glb'
        _check(output.is_file(), 'TOOL_FAILED', 'glTF Transform wrote no output.')
        size = output.stat().st_size
        _check(size < len(payload), 'NO_GAIN', 'The compressed file is not smaller than the source.',
               expected=len(payload), observed=size)
        compressed = output.read_bytes()
        with _guard('OUTPUT', 'The compressed file could not be read back and measured.', 'Try another profile.'):
            required = sorted(_required_extensions(compressed))
            require(required == PROFILES[profile], 'MODEL3D_EXTENSION', 'The profile was not applied.')
        warnings = _validate(output, timeout)
        decoded = output
        if required != [QUANTIZATION]:
            _run([*command, 'copy', 'output.glb', 'decoded.glb'], root, timeout)
            decoded = root / 'decoded.glb'
        with _guard('OUTPUT', 'The compressed file could not be read back and measured.', 'Try another profile.'):
            result = _read_output(decoded, limits)
            measured = _measure(source, result, position_bits)
        _check(measured is not None, 'MISMATCH', 'The compressed triangles, attributes or textures differ from the source.',
               correction='Raise the position precision, or try another profile.')
        error, collapsed = measured
        _check(error <= tolerance_m, 'TOLERANCE', 'Compression moves a vertex further than the tolerance.',
               expected=tolerance_m, observed=error, correction='Raise the position precision or the tolerance.')

        def total(meshes, count):
            return sum(count(item) * len(mesh['worlds']) for mesh in meshes for item in mesh['primitives'])

        record = validate_record(dict(
            schema_version=1, kind=KIND, profile=profile, position_bits=position_bits,
            tool=dict(name='gltf-transform', version=version and version[1]),
            source=dict(sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload)),
            output=dict(path=MODEL, sha256=hashlib.sha256(compressed).hexdigest(), bytes=size),
            extensions_required=required, mesh_instances=sum(len(mesh['worlds']) for mesh in source),
            triangles=total(source, lambda item: len(item['triangles'])),
            source_vertices=total(source, lambda item: item['vertices']),
            output_vertices=total(result, lambda item: item['vertices']),
            collapsed_triangles=collapsed, tolerance_m=tolerance_m, max_position_error_m=error,
            validator=dict(name='khronos-gltf-validator', errors=0, warnings=warnings)))
        stage = Path(tempfile.mkdtemp(prefix='.model3d-compress-', dir=destination.parent))
        try:
            (stage / MODEL).write_bytes(compressed)
            (stage / MANIFEST).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            _rename_no_replace(stage, destination)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    return record


@contextmanager
def _guard_io():
    try:
        yield
    except OSError as exc:
        # str(exc) would name a local path.
        raise RigError('MODEL3D_COMPRESS_IO', 'A temporary or destination file could not be written.',
                       stage='model3d-compress', observed=exc.strerror) from None


def _validate(path, timeout):
    """Require a Khronos validator report without errors; return its warning count."""
    from rig_interop import validate_gltf
    try:
        report = validate_gltf(path, timeout=min(120, timeout))
    except (RigError, ValueError) as exc:
        raise RigError('MODEL3D_COMPRESS_VALIDATOR', 'The Khronos validator could not check the compressed file.',
                       stage='model3d-compress',
                       observed=exc.report['code'] if isinstance(exc, RigError) else type(exc).__name__,
                       correction='Install Node and the tools/rig packages.') from None
    issues = report['issues']
    _check(report['ok'], 'INVALID', 'The Khronos validator rejected the compressed file.',
           observed=dict(errors=issues.get('numErrors'), truncated=issues.get('truncated')))
    return issues['numWarnings']


def capabilities():
    """Report what can be found, without importing a package or starting a tool."""
    try:
        tool = bool(find_tool())
    except RigError:
        tool = False
    packages = {}
    for name in ('numpy', 'jsonschema'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(schema_version=1, implementation_version=VERSION, discovery_only=True,
                executables={'gltf-transform': dict(available=tool), 'node': dict(available=shutil.which('node') is not None)},
                packages={name: dict(installed=version is not None, version=version) for name, version in packages.items()},
                profiles=list(PROFILES), tolerance_m=TOLERANCE_M, position_bits=POSITION_BITS,
                not_implemented=['mesh-simplification', 'texture-compression', 'rigged-or-animated-models',
                                 'normal-and-texture-coordinate-error'], network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='Report the optional tools without running them.')
    run = commands.add_parser('compress', help='Compress one standalone GLB and measure the result.')
    run.add_argument('--file', required=True, help='Unrigged GLB with embedded buffers and images.')
    run.add_argument('--destination', required=True, help='New directory; never replaces an existing one.')
    run.add_argument('--profile', choices=list(PROFILES), default='quantize')
    run.add_argument('--tolerance-m', type=float, default=TOLERANCE_M, help='Largest allowed vertex move in meters.')
    run.add_argument('--position-bits', type=int, default=POSITION_BITS,
                     help=f'Position precision, {MINIMUM_BITS} to {MAXIMUM_BITS} bits.')
    run.add_argument('--gltf-transform', help='glTF Transform CLI file (default: HATCH_GLTF_TRANSFORM, then PATH).')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else compress(
            args.file, args.destination, profile=args.profile, tolerance_m=args.tolerance_m,
            position_bits=args.position_bits, executable=args.gltf_transform)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
