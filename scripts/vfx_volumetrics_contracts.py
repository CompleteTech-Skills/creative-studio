"""Additive volumetric VFX v1 contracts; importing them loads no numeric backend.

Four records describe procedural density fields, god-ray rigs, particle splash
caches and spatial compositor effects. Validation checks shape, bounds and
internal consistency. It never synthesizes a volume, builds a mesh or renders.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math
import unicodedata

from animation3d_time import MAX_FRAMES, rate
from model3d_contracts import IDENTIFIER_PATTERN, LIMITS as MODEL3D_LIMITS, schemas as model3d_schemas
from rig_contracts import DEFAULT_LIMITS, arr, obj, ref
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
STAGE = 'vfx-volumetrics'
CLOUD, GOD_RAYS, SPLASH, COMPOSITOR = KINDS = (
    'volume-cloud-field', 'volume-god-ray-rig', 'particle-splash-cache', 'vfx-compositor-fx')
FLOAT_BYTES = 4
MINIMUM_CELL_M = 1e-6
# 512 cells per axis leaves 16 bytes for each cell within the memory ceiling.
LIMITS = dict(voxels=512**3, particles=MODEL3D_LIMITS['vertices'], vertices=MODEL3D_LIMITS['vertices'],
              triangles=MODEL3D_LIMITS['triangles'], frames=DEFAULT_LIMITS['duration'] * DEFAULT_LIMITS['fps'],
              memory_bytes=DEFAULT_LIMITS['memory_bytes'], cache_bytes=MODEL3D_LIMITS['total_bytes'],
              timeout_seconds=DEFAULT_LIMITS['timeout_seconds'])
# Little-endian float32 columns of one particle: position and radius, then velocity.
POINT_COLUMNS = {'position-radius': 4, 'position-radius-velocity': 7}
VELOCITY_EXPORTS = ('none', 'points', 'vertices')
GOBO_PATTERNS = ('leaves', 'slats', 'ripples')
EFFECTS = ('heat_haze', 'caustics', 'aerial_haze')


def _nullable(schema):
    return {'anyOf': [schema, {'type': 'null'}]}


@lru_cache(maxsize=1)
def _definitions():
    # One portable path and digest contract rather than an independent policy.
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = obj({name: file[name] for name in ('path', 'sha256', 'bytes')})
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')

    def number(minimum, maximum):
        return dict(type='number', minimum=minimum, maximum=maximum)

    def positive(maximum):
        return dict(type='number', exclusiveMinimum=0, maximum=maximum)

    def whole(minimum, maximum):
        return dict(type='integer', minimum=minimum, maximum=maximum)

    def limits(*names):
        return obj({name: whole(1, LIMITS[name]) for name in names})

    def document(kind, fields):
        fields = dict(schema_version={'const': 1}, kind={'const': kind}, id=identifier, version=version, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)),
                   list(fields))

    coordinate, fraction = number(-1e9, 1e9), number(0, 1)
    vector = arr(coordinate, 3, 3)
    seed, frequency, evolution = whole(0, 2**32 - 1), positive(1000), number(0, 1000)
    fps = obj(dict(numerator=whole(1, 1_000_000), denominator=whole(1, 1_000_000)))
    bounds = obj(dict(minimum=vector, maximum=vector))
    grid = obj(dict(cells=arr(whole(1, 4096), 3, 3), border_cells=whole(1, 64), bounds_m=bounds))
    medium = obj(dict(extinction_per_m=positive(1000), scattering_albedo=arr(fraction, 3, 3),
                      anisotropy=number(-.95, .95)))

    cloud = document(CLOUD, dict(
        seed=seed, grid=grid, medium=medium,
        noise=obj(dict(worley_weight=fraction, frequency_per_m=frequency, octaves=whole(1, 12), gain=fraction,
                       coverage=positive(1))),
        falloff=obj({name: fraction for name in ('bottom_fade', 'top_fade', 'side_fade')}),
        animation=_nullable(obj(dict(fps=fps, frame_count=whole(1, LIMITS['frames']),
                                     wind_m_per_s=arr(number(-1000, 1000), 3, 3), evolution_hz=evolution))),
        limits=limits('voxels', 'memory_bytes', 'cache_bytes', 'timeout_seconds')))

    pattern = {'oneOf': [
        obj(dict(type={'const': 'image'}, file=ref('file'))),
        obj(dict(type={'const': 'procedural'}, style={'enum': list(GOBO_PATTERNS)}, seed=seed, openness=fraction,
                 feature_size_m=positive(1e6)))]}
    god_rays = document(GOD_RAYS, dict(
        # Bounds are required, so a record cannot ask for an unbounded world volume.
        domain=obj(dict(bounds_m=bounds, medium=medium)), light=ref('file'),
        gobo=_nullable(obj(dict(center_m=vector, rotation_xyzw=arr(number(-1, 1), 4, 4),
                                size_m=arr(positive(1e6), 2, 2), pattern=pattern))),
        cycles=obj(dict(volume_step_rate=number(.1, 100), volume_max_steps=whole(2, 1024),
                        volume_bounces=whole(0, 16)))))

    splash = document(SPLASH, dict(
        fps=fps, start_frame=whole(0, MAX_FRAMES), point_layout={'enum': list(POINT_COLUMNS)},
        frames=arr(obj(dict(particles=whole(0, LIMITS['particles']), points=_nullable(ref('file')))),
                   1, LIMITS['frames']),
        surface=_nullable(obj(dict(grid=grid, iso_level=dict(type='number', exclusiveMinimum=0, exclusiveMaximum=1),
                                   influence_radius=dict(type='number', exclusiveMinimum=1, maximum=8),
                                   max_stretch=number(1, 16)))),
        velocity_export={'enum': list(VELOCITY_EXPORTS)},
        limits=limits('particles', 'voxels', 'vertices', 'triangles', 'memory_bytes', 'cache_bytes',
                      'timeout_seconds')))

    compositor = document(COMPOSITOR, dict(
        seed=seed,
        caustics=_nullable(obj(dict(scale_m=positive(1e6), intensity=positive(100), evolution_hz=evolution))),
        aerial_haze=_nullable(obj(dict(extinction_per_m=positive(1000), scatter_rgb=arr(number(0, 100_000), 3, 3),
                                       base_height_m=coordinate, height_falloff_per_m=number(0, 1000)))),
        heat_haze=_nullable(obj(dict(amplitude_px=positive(256), frequency_per_px=positive(.5),
                                     octaves=whole(1, 12), evolution_hz=evolution,
                                     depth_range_m=_nullable(arr(number(0, 1e9), 2, 2)))))))
    return dict(file=file, documents={CLOUD: cloud, GOD_RAYS: god_rays, SPLASH: splash, COMPOSITOR: compositor})


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    definitions = deepcopy(_definitions())
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
        'description': 'Structural validation only; runtime checks grids, limits, references and exact payloads.',
        '$defs': {'file': deepcopy(definitions['file'])}, **document}
        for kind, document in definitions['documents'].items()}


def file_references(value):
    """Return (location, record) for each payload a structurally valid document declares."""
    files = [(f'/frames/{index}/points', frame['points']) for index, frame in enumerate(value.get('frames', []))]
    if value['kind'] == GOD_RAYS:
        files += [('/light', value['light']),
                  ('/gobo/pattern/file', ((value['gobo'] or {}).get('pattern') or {}).get('file'))]
    files += [(f'/extensions/{index}/payload', item['payload'])
              for index, item in enumerate(value.get('extensions', []))]
    return [(where, item) for where, item in files if item is not None]


def _check(condition, code, message, where, **details):
    require(condition, code, message, asset=where, stage=STAGE, **details)


def _extent(bounds, where):
    extent = [high - low for low, high in zip(bounds['minimum'], bounds['maximum'])]
    _check(min(extent) > 0, 'VFX_BOUNDS', 'Each maximum must be above its minimum.', where)
    return extent


def cell_size_m(grid, where='/grid'):
    """Return the size of one cell along X, Y and Z, or refuse inverted or vanishing cells."""
    size = [length / cells for length, cells in zip(_extent(grid['bounds_m'], where + '/bounds_m'), grid['cells'])]
    _check(min(size) >= MINIMUM_CELL_M, 'VFX_GRID', 'Grid cells are too small.', where, expected=MINIMUM_CELL_M,
           observed=min(size))
    return size


def _grid(grid, limits, where):
    """Check one grid against its declared limits and return its number of cells."""
    cell_size_m(grid, where)
    _check(min(grid['cells']) > 2 * grid['border_cells'], 'VFX_GRID',
           'The empty border leaves no cells inside the grid.', where + '/border_cells')
    voxels = math.prod(grid['cells'])
    for name, needed in (('voxels', voxels), ('memory_bytes', voxels * FLOAT_BYTES)):
        _check(needed <= limits[name], 'VFX_LIMIT', 'The grid exceeds its declared limit.', '/limits/' + name,
               expected=limits[name], observed=needed)
    return voxels


def _cloud(value):
    voxels, animation = _grid(value['grid'], value['limits'], '/grid'), value['animation']
    if animation is not None:
        rate(animation['fps'])
    needed = voxels * FLOAT_BYTES * (animation['frame_count'] if animation else 1)
    _check(needed <= value['limits']['cache_bytes'], 'VFX_LIMIT', 'All frames together exceed the declared limit.',
           '/limits/cache_bytes', expected=value['limits']['cache_bytes'], observed=needed)


def _god_rays(value):
    _extent(value['domain']['bounds_m'], '/domain/bounds_m')
    gobo = value['gobo']
    _check(gobo is None or abs(math.hypot(*gobo['rotation_xyzw']) - 1) <= 1e-6, 'VFX_ROTATION',
           'Rotation must be a unit XYZW quaternion.', '/gobo/rotation_xyzw')


def _splash(value):
    limits, layout = value['limits'], value['point_layout']
    rate(value['fps'])
    _check(value['start_frame'] + len(value['frames']) <= MAX_FRAMES, 'VFX_FRAMES',
           'The sequence runs past the last frame of the animation clock.', '/start_frame', expected=MAX_FRAMES)
    for index, frame in enumerate(value['frames']):
        count, points, where = frame['particles'], frame['points'], f'/frames/{index}'
        _check(count <= limits['particles'], 'VFX_LIMIT', 'The frame has more particles than its declared limit.',
               where + '/particles', expected=limits['particles'], observed=count)
        size = count * POINT_COLUMNS[layout] * FLOAT_BYTES
        _check((points or dict(bytes=0))['bytes'] == size, 'VFX_POINTS',
               'Point data must hold exactly the declared particles; a frame without particles has none.',
               where + '/points', expected=size)
    surface, export = value['surface'], value['velocity_export']
    if surface is not None:
        _grid(surface['grid'], limits, '/surface/grid')
    _check(export == 'none' or layout == 'position-radius-velocity', 'VFX_VELOCITY',
           'The points carry no velocity to export.', '/velocity_export')
    _check(export != 'vertices' or surface is not None, 'VFX_VELOCITY',
           'Velocity on vertices needs a surface.', '/velocity_export')


def _compositor(value):
    _check(any(value[name] is not None for name in EFFECTS), 'VFX_EFFECT', 'Declare at least one effect.', '/')
    depth_range = (value['heat_haze'] or {}).get('depth_range_m')
    _check(depth_range is None or depth_range[0] < depth_range[1], 'VFX_BOUNDS',
           'The near depth must be below the far depth.', '/heat_haze/depth_range_m')


_SEMANTICS = {CLOUD: _cloud, GOD_RAYS: _god_rays, SPLASH: _splash, COMPOSITOR: _compositor}


def _innermost(error):
    """Name the wrong field inside a union, when the value plainly selects one branch."""
    while error.context:
        branches = {}
        for item in error.context:
            branches.setdefault(item.schema_path[0], []).append(item)
        selected = [items for items in branches.values()
                    if not any((item.validator, *item.path) in (('type',), ('const', 'type')) for item in items)]
        if len(selected) != 1:
            break
        error = selected[0][0]
    return error


def _schema_check(value, kind):
    try:
        from jsonschema import Draft202012Validator, validators
        schema = schemas()[kind + '.schema.json']  # The shared Model3D file record can load Pillow.
    except ImportError as exc:
        raise RigError('VFX_DEPENDENCY', 'Install Pillow and requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 8.0 an integer, but a consumer cannot use it as an array size.
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schema)
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('VFX_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from exc
    if error is None:
        return
    error = _innermost(error)
    # Library messages repeat the rejected value or field name, which may be a local path.
    # Every name used here comes from the schema.
    message, expected = 'This value is not valid here.', error.validator_value
    if error.validator == 'required':
        message = 'This object lacks a required field.'
        expected = [name for name in error.validator_value if name not in error.instance]
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', list(error.schema['properties'])
    elif error.context or error.validator == 'pattern':
        expected = None  # A whole schema or a long expression would not help.
    raise RigError('VFX_SCHEMA', message, stage=STAGE, asset='/' + '/'.join(map(str, error.absolute_path)),
                   expected=expected if expected is None else {error.validator: expected})


def validate_contract(value):
    """Validate strict shape and internal consistency; never read files or run an effect."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'VFX_KIND', 'Expected a versioned volumetric VFX document.', stage=STAGE,
            expected=list(KINDS))
    _schema_check(value, kind)
    _SEMANTICS[kind](value)
    files, aliases = {}, {}
    for where, item in file_references(value):
        path = portable_name(item['path'])
        alias = unicodedata.normalize('NFC', path).casefold()
        _check(path == unicodedata.normalize('NFC', path) and aliases.setdefault(alias, path) == path, 'VFX_PATH',
               'Paths must use Unicode NFC and must not case-collide.', where)
        _check(files.setdefault(path, item) == item, 'VFX_HASH_CONFLICT', 'Conflicting records for the same path.',
               where)
    total = sum(item['bytes'] for item in files.values())
    limit = value.get('limits', LIMITS)['cache_bytes']
    _check(total <= limit, 'VFX_LIMIT', 'Declared payloads exceed the total file limit.', '/', expected=limit,
           observed=total)
    return value
