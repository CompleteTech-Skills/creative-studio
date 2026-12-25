"""Point-cloud filter, scan alignment and surface v1 contracts; importing them loads only the standard library.

Validation checks shape, bounds and internal consistency. It filters no cloud, aligns no scans and
builds no surface.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math

from camera3d_contracts import ID, PATH, SHA, VERSION as SEMVER, arr, enum, integer, nullable, obj, portable_path
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
STAGE = 'pointcloud'
FILTER, ICP, RECON = KINDS = ('pointcloud-filter-spec', 'pointcloud-icp-spec', 'pointcloud-recon-spec')
MAX_POINTS = 500_000
REGISTRATION_MODES = ('point_to_point', 'point_to_plane')
INITIAL_ALIGNMENTS = ('none', 'principal_axes')
# The limits of lengths refuse most values that were meant as millimeters. They can be raised later, but not lowered.
LIMITS = dict(points=MAX_POINTS, coordinate_m=1000, voxel_size_m=.1, radius_m=.5, neighbors=128, sor_std_ratio=10,
              sor_passes=10, iterations=100, rmse_epsilon_m=.001, grid_resolution=128, screening_weight=1000,
              extensions=32, file_bytes=256 * 1024 ** 2, total_bytes=1024 ** 3)
# A trim_quantile has to be greater than its minimum; every other value may equal it.
MINIMUMS = dict(length_m=1e-5, sor_k=4, normal_k=3, trim_quantile=.2, grid_resolution=16)
# How far the length of a normal may be from 1.
UNIT_TOLERANCE = 1e-5
# Empty cells between the points and each side of the grid, so that a closed surface stays inside it.
MARGIN_CELLS = 2
AXES = dict(unit='meter', axes='right-handed-x-right-y-up-z-forward')
# Every record repeats its block, so a reader never has to guess a unit, a direction or an order.
CONVENTIONS = {
    FILTER: dict(AXES, order='voxels-then-outliers-then-normals',
                 voxels='centered-on-whole-multiples-of-voxel_size_m-one-mean-point-each',
                 outliers='mean-distance-to-the-sor_k-nearest-other-points-above-mean-plus-ratio-times-population-std',
                 normals='length-1-out-of-the-solid-or-toward-the-side-that-was-scanned', colors='linear'),
    ICP: dict(AXES, transform='source-to-target-4x4-rows-for-column-vectors',
              pairs='each-source-point-with-its-nearest-target-point',
              trim='keep-the-closest-trim_quantile-of-the-pairs',
              iteration='pair-trim-solve-move-then-rmse-of-the-same-pairs'),
    RECON: dict(AXES, grid='samples-along-the-longest-side-with-two-empty-cells-at-each-end',
                field='negative-inside', kernel='(1-(distance/smoothing_radius_m)^2)^4',
                triangles='counterclockwise-from-outside', colors='linear')}


@lru_cache(maxsize=1)
def _definitions():
    file = obj(dict(path=PATH, sha256=SHA, bytes=integer(1, LIMITS['file_bytes'])))

    def described(schema, meaning):
        return dict(schema, description=meaning)

    def length(limit, meaning):
        return dict(type='number', minimum=MINIMUMS['length_m'], maximum=LIMITS[limit], description=meaning)

    def above(low, high, meaning):
        return dict(type='number', exclusiveMinimum=low, maximum=high, description=meaning)

    def document(kind, fields):
        fields = dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': kind}, id=ID, version=SEMVER,
                      conventions={'const': CONVENTIONS[kind]}, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        extensions = arr(obj(dict(namespace=ID, payload=file)), 0, LIMITS['extensions'])
        return obj(dict(fields, extensions=extensions), fields)

    outliers = obj(dict(
        sor_k=described(integer(MINIMUMS['sor_k'], LIMITS['neighbors']),
                        'Nearest other points whose mean distance is compared.'),
        sor_std_ratio=above(0, LIMITS['sor_std_ratio'],
                            'Standard deviations above the mean at which a point becomes an outlier.'),
        sor_passes=described(integer(1, LIMITS['sor_passes']),
                             'How often the test runs, each time on the points that are left.')))
    normals = obj(dict(
        normal_k=described(integer(MINIMUMS['normal_k'], LIMITS['neighbors']),
                           'Most nearest other points that are used.'),
        normal_radius_m=length('radius_m', 'Points farther away than this are not used.')))
    return {
        FILTER: document(FILTER, dict(
            max_points=described(integer(1, MAX_POINTS), 'A cloud with more points is refused, never thinned.'),
            voxel_size_m=nullable(length('voxel_size_m', 'Edge of the cells that are merged. Null skips this step.')),
            outlier_removal=described(nullable(outliers), 'Statistical outlier removal. Null skips this step.'),
            normals=described(nullable(normals), 'Normals from the shape around each point. Null keeps the normals '
                                                 'that the cloud has.'))),
        ICP: document(ICP, dict(
            registration_mode=described(enum(*REGISTRATION_MODES), 'Distance that is made small. point_to_plane '
                                        'needs normals on the target.'),
            initial_alignment=described(enum(*INITIAL_ALIGNMENTS), 'What happens before the first iteration.'),
            max_iterations=integer(1, LIMITS['iterations']),
            trim_quantile=above(MINIMUMS['trim_quantile'], 1, 'Share of the pairs that is kept, the closest first.'),
            rmse_epsilon_m=above(0, LIMITS['rmse_epsilon_m'],
                                 'Stop when the RMSE changes by no more than this in one iteration.'))),
        RECON: document(RECON, dict(
            grid_resolution=described(integer(MINIMUMS['grid_resolution'], LIMITS['grid_resolution']),
                                      'Grid samples along the longest side, margins included.'),
            smoothing_radius_m=length('radius_m', 'Points farther than this from a place have no effect there. '
                                                  'Greater is smoother.'),
            screening_weight=dict(type='number', minimum=0, maximum=LIMITS['screening_weight'],
                                  description='How far the positions correct the direction of the surface. '
                                              '0 trusts the normals alone.'),
            interpolate_colors=described(dict(type='boolean'), 'Give the surface the colors of the points around it.'),
            require_manifold=described(dict(type='boolean'), 'Refuse a surface that is open or not a manifold, '
                                                             'instead of only reporting it.')))}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
        'description': 'Structural validation only; runtime checks the point limit, normal radius, clouds and files.',
        **deepcopy(document)} for kind, document in _definitions().items()}


def file_references(value):
    """Return (location, record) for each file a structurally valid document declares."""
    return [(f'/extensions/{index}/payload', item['payload'])
            for index, item in enumerate(value.get('extensions', []))]


def _check(condition, code, message, where, **details):
    require(condition, 'POINTCLOUD_' + code, message, asset=where, stage=STAGE, **details)


# What the records mean in numbers, for the steps that use them

def voxel_cell(point, voxel_size_m):
    """Return the three whole numbers of the cell that a point belongs to.

    Cell i reaches from (i - 1/2) to (i + 1/2) times the size, with the lower end included.
    """
    return tuple(math.floor(part / voxel_size_m + .5) for part in point)


def kept_pairs(trim_quantile, pairs):
    """Return how many of this many pairs an iteration keeps: the share, rounded up."""
    # Without the small step, 0.55 of 100 would round up to 56.
    return min(pairs, math.ceil(trim_quantile * pairs - 1e-6))


def grid_layout(grid_resolution, minimum, maximum):
    """Return (first sample, cell size, samples per axis) of the grid around points with these bounds."""
    extent = [high - low for low, high in zip(minimum, maximum)]
    smallest = MINIMUMS['length_m']
    _check(all(math.isfinite(side) and side >= 0 for side in extent) and max(extent) >= smallest, 'GRID',
           'The points need finite bounds that are not all in one place.', '/grid_resolution',
           expected=dict(minimum_m=smallest))
    cell = max(extent) / (grid_resolution - 1 - 2 * MARGIN_CELLS)
    # Rounding must not add a sample: the longest side has exactly grid_resolution of them.
    samples = tuple(max(1, math.ceil(side / cell - 1e-6)) + 1 + 2 * MARGIN_CELLS for side in extent)
    first = tuple((low + high) / 2 - (count - 1) * cell / 2 for low, high, count in zip(minimum, maximum, samples))
    return first, cell, samples


def _count(values, name):
    try:
        return len(values)
    except TypeError:
        raise RigError('POINTCLOUD_CLOUD', 'Expected a list or an array with one row for each point.', stage=STAGE,
                       asset=name) from None


def _rows(values, name, widths):
    """Yield (place, row) for a list or array of rows, after checking each row for its width and for numbers."""
    for start in range(0, len(values), 4096):
        part = values[start:start + 4096]
        for index, row in enumerate(part.tolist() if hasattr(part, 'tolist') else part, start):
            where, row = f'{name}/{index}', row.tolist() if hasattr(row, 'tolist') else row
            size = len(row) if isinstance(row, (list, tuple)) else None
            _check(size in widths, 'CLOUD', 'This row has a wrong number of values.', where, expected=list(widths),
                   observed=size)
            widths = (size,)  # Every row is as wide as the first one.
            _check(all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in row), 'CLOUD',
                   'This row holds something that is not a number.', where)
            # A whole number is always finite, and Python cannot turn a huge one into a float.
            require(all(isinstance(item, int) or math.isfinite(item) for item in row), 'RIG_NONFINITE',
                    'Numbers must be finite.', asset=where, stage=STAGE)
            yield where, row


def check_cloud(positions, normals=None, colors=None, *, max_points=MAX_POINTS):
    """Check one cloud, given as lists or arrays with a row for each point, and return its number of points.

    Positions are canonical meters, normals have the length 1, and colors are linear RGB or RGBA
    from 0 to 1. Pass the max_points of a filter spec to apply it. Counts are checked before any row.
    """
    count, limit = _count(positions, 'positions'), min(max_points, MAX_POINTS)
    _check(0 < count <= limit, 'LIMIT', 'The cloud is empty or has too many points.', 'positions',
           expected=dict(minimum=1, maximum=limit), observed=count)
    for name, values in (('normals', normals), ('colors', colors)):
        if values is not None:
            size = _count(values, name)
            _check(size == count, 'CLOUD', 'Every point needs one row.', name, expected=count, observed=size)
    far = LIMITS['coordinate_m']
    for where, row in _rows(positions, 'positions', (3,)):
        _check(all(-far <= item <= far for item in row), 'CLOUD', 'This point is too far from the origin. Move the '
               'cloud closer, or convert it to meters.', where, expected=dict(maximum_m=far))
    for where, row in () if normals is None else _rows(normals, 'normals', (3,)):
        # The first test keeps huge whole numbers away from the square root.
        _check(all(-2 < item < 2 for item in row) and abs(math.hypot(*row) - 1) <= UNIT_TOLERANCE, 'NORMAL',
               'A normal needs a length of 1.', where)
    for where, row in () if colors is None else _rows(colors, 'colors', (3, 4)):
        _check(all(0 <= item <= 1 for item in row), 'COLOR', 'Colors must be linear values from 0 to 1.', where)
    return count


# Checks of a record

def _filter(value):
    voxel, outliers, normals = value['voxel_size_m'], value['outlier_removal'], value['normals']
    if outliers is not None:
        _check(value['max_points'] > outliers['sor_k'], 'LIMIT', 'No cloud can have enough points for sor_k.',
               '/max_points', expected=dict(more_than=outliers['sor_k']), observed=value['max_points'])
    if voxel is not None and normals is not None:
        _check(normals['normal_radius_m'] > voxel, 'RADIUS', 'After merging, points are about one voxel_size_m apart, '
               'so a radius this small finds too few of them. Two to four times the voxel size works well.',
               '/normals/normal_radius_m', expected=dict(more_than=voxel), observed=normals['normal_radius_m'])


def _schema_check(value, kind):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('POINTCLOUD_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 4.0 an integer, but a consumer cannot count with it. Decimals do not mix with floats.
    strict = Draft202012Validator.TYPE_CHECKER.redefine_many(dict(
        integer=lambda checker, item: type(item) is int,
        number=lambda checker, item: isinstance(item, (int, float)) and not isinstance(item, bool)))
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('POINTCLOUD_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from exc
    if error is None:
        return
    while error.validator == 'anyOf':  # nullable(): the value is not null, so the error is in the first branch.
        error = next(item for item in error.context if item.schema_path[0] == 0)
    # Library messages repeat the rejected value or field name, which may be a local path.
    # Every name used here comes from the schema.
    where, message = '/' + '/'.join(map(str, error.absolute_path)), 'This value is not valid here.'
    expected = {error.validator: error.validator_value}
    if error.validator == 'required':
        message = 'This object lacks a required field.'
        expected = dict(required=[name for name in error.validator_value if name not in error.instance])
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', dict(properties=list(error.schema['properties']))
    elif error.validator == 'pattern':
        expected = None  # A long expression would not help.
    raise RigError('POINTCLOUD_SCHEMA', message, stage=STAGE, asset=where, expected=expected)


def _files(value):
    files = {}
    for where, item in file_references(value):
        try:
            portable_path(item['path'])
            portable_name(item['path'])  # Also refuses names that are not valid UTF-8.
        except ValueError:
            raise RigError('POINTCLOUD_PATH', 'Use a relative path that is portable to every system.', stage=STAGE,
                           asset=where) from None
        first = files.setdefault(item['path'].casefold(), item)
        _check(first == item, 'PATH', 'Two records disagree about one file, or their paths differ only in case.', where)
    total = sum(item['bytes'] for item in files.values())
    _check(total <= LIMITS['total_bytes'], 'LIMIT', 'The declared files are too large together.', '/',
           expected=LIMITS['total_bytes'], observed=total)


def validate_contract(value):
    """Validate strict shape and internal consistency; never read a file or a cloud."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'POINTCLOUD_KIND', 'Expected one of the three point-cloud record kinds.', stage=STAGE,
            expected=list(KINDS))
    _schema_check(value, kind)
    if kind == FILTER:
        _filter(value)
    _files(value)
    return value
