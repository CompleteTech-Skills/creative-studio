"""3D-to-2D sprite bridge contracts and shared orthographic framing.

Documents describe intent and evidence; they never prove that pixels were
rendered or approved. Importing this module needs no 2D, 3D or image package,
and every calculation here is plain Python.

World space is the rig convention: right-handed, +Y up, +Z character forward,
meters. Pixels are measured from the top-left cell corner, +Y down, on edges.
"""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path

from rig_errors import finite_json, object_hash, portable_name, read_json, require

ROOT = Path(__file__).resolve().parents[1]
BUILTIN_PROFILE = 'codex-v1'
RESAMPLING = ('nearest', 'bilinear', 'bicubic', 'lanczos')
PROVENANCE = '3d-rendered'
MIN_EXTENT_M = 1e-3
# Azimuth is where the camera stands around +Y: 0 looks at the character's face
# and 90 stands on +X. A right profile therefore needs the camera on -X.
VIEWS = {'front': (0, 0), 'left_profile': (90, 0), 'back': (180, 0), 'right_profile': (270, 0)}


@lru_cache(maxsize=1)
def definitions():
    from rig_contracts import arr, obj
    end = r'(?![\s\S])'
    identifier = dict(type='string', pattern=r'^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}' + end)
    # Runtime additionally rejects the 2D profile's reserved state names.
    state_id = dict(type='string', pattern=r'^[a-z0-9][a-z0-9-]*' + end)
    digest = dict(type='string', pattern=r'^[0-9a-f]{64}' + end)
    text = dict(type='string', minLength=1, maxLength=4096)
    path = dict(type='string', minLength=1, maxLength=1024)
    number = dict(type='number', minimum=-1e9, maximum=1e9)
    positive = dict(type='number', exclusiveMinimum=0, maximum=1e9)
    seconds = dict(type='number', minimum=0, maximum=120)
    nullable = lambda value: {'anyOf': [value, {'type': 'null'}]}
    vector = arr(number, 3, 3)
    margin = dict(type='integer', minimum=0, maximum=2047)
    file = obj(dict(path=path, sha256=digest, bytes=dict(type='integer', minimum=0, maximum=1024**3)))

    def document(kind, fields):
        fields = dict(schema_version=dict(type='integer', const=1), kind={'const': kind}, id=identifier,
                      version=dict(type='string', pattern=r'^(0|[1-9][0-9]{0,8})(\.(0|[1-9][0-9]{0,8})){2}' + end), **fields)
        # Later work can attach payloads without a new version. This has the shape of the
        # Model3D list, repeated because that module needs Pillow.
        return obj(dict(fields, extensions=arr(obj(dict(namespace=identifier, payload=file)), 0, 32)), list(fields))
    supersample = dict(type='integer', minimum=1, maximum=4)
    view = obj(dict(azimuth_deg=dict(type='number', minimum=0, exclusiveMaximum=360),
                    elevation_deg=dict(type='number', minimum=-90, maximum=90)))
    review = obj(dict(status={'enum': ['pending', 'approved', 'rejected']},
                      framing_sha256=nullable(digest), reviewer=nullable(text),
                      reviewer_kind=nullable({'enum': ['human', 'agent', 'synthetic-test']}), note=text))
    review['if'] = {'properties': {'status': {'const': 'pending'}}}
    review['else'] = {'properties': {'framing_sha256': digest, 'reviewer': text,
                                     'reviewer_kind': {'enum': ['human', 'agent', 'synthetic-test']}}}
    source_kind = {'enum': ['rig', 'model3d']}
    binding = obj(dict(clip=nullable(identifier), view=view, root_motion={'enum': ['in-place', 'embedded']}))
    spec = document('bridge-3d-to-2d-spec', dict(
        source=obj(dict(kind=source_kind, path=path, sha256=digest)),
        profile=obj(dict(id=state_id, path=nullable(path), sha256=digest)),
        states=dict(type='object', propertyNames=state_id, additionalProperties=binding,
                    minProperties=1, maxProperties=256),
        framing=obj(dict(margin_px=margin, review=review)),
        output=obj(dict(supersample=supersample, resampling={'enum': list(RESAMPLING)})),
        provenance={'const': PROVENANCE}))
    viewport = obj(dict(cell_px=arr(dict(type='integer', minimum=1, maximum=4096), 2, 2), margin_px=margin,
                        supersample=supersample, pixels_per_meter=positive,
                        ortho_width_m=positive, ortho_height_m=positive, pivot_px=arr(number, 2, 2),
                        camera_distance_m=positive, near_m=positive, far_m=positive))
    frame = obj(dict(index=dict(type='integer', minimum=0, maximum=63), time=seconds,
                     root_offset_m=vector, sha256=digest))
    state = obj(dict(state=state_id, clip=nullable(identifier), view=view,
                     view_matrix=arr(arr(number, 4, 4), 4, 4), pixel_bounds=arr(number, 4, 4),
                     frames=arr(frame, 1, 64)))
    receipt = document('bridge-sprite-sheet-receipt', dict(
        spec_sha256=digest, framing_sha256=digest,
        source=obj(dict(kind=source_kind, sha256=digest, fixture={'type': 'boolean'})),
        profile=obj(dict(id=state_id, sha256=digest)), viewport=viewport, states=arr(state, 1, 256),
        provenance={'const': PROVENANCE}, review_status={'const': 'pending'}))
    return dict(BridgeSpec=spec, SpriteSheetReceipt=receipt)


KINDS = {'bridge-3d-to-2d-spec': 'BridgeSpec', 'bridge-sprite-sheet-receipt': 'SpriteSheetReceipt'}


def schemas():
    return {name + '.schema.json': {'$schema': 'https://json-schema.org/draft/2020-12/schema',
            'title': 'Hatch ' + name + ' v1', **definitions()[kind]} for name, kind in KINDS.items()}


def _schema_errors(value, schema):
    # JSON Schema calls 8.0 an integer; these documents require a real one.
    from jsonschema import Draft202012Validator, validators
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    return next(validators.extend(Draft202012Validator, type_checker=strict)(schema).iter_errors(value), None)


def _check_schema(value, schema, code):
    finite_json(value)
    error = _schema_errors(value, schema)
    require(error is None, code, error.message if error else '', stage='bridge',
            asset='.'.join(map(str, error.absolute_path)) if error else None)


def validate(value):
    """Check one spec or receipt by itself; files and geometry stay untrusted."""
    require(isinstance(value, dict) and value.get('kind') in KINDS, 'BRIDGE_KIND',
            'Expected a bridge spec or sprite-sheet receipt.', stage='bridge', expected=sorted(KINDS))
    _check_schema(value, definitions()[KINDS[value['kind']]], 'BRIDGE_SCHEMA')
    for item in value.get('extensions', []):
        portable_name(item['payload']['path'])
    if value['kind'] == 'bridge-3d-to-2d-spec':
        for name in (value['source']['path'], value['profile']['path']):
            if name is not None:
                portable_name(name)
        require(value['profile']['path'] is not None or value['profile']['id'] == BUILTIN_PROFILE,
                'BRIDGE_PROFILE', 'Only codex-v1 is built in; give the path of any other profile.', stage='bridge')
        require(value['source']['kind'] == 'rig' or all(b['clip'] is None for b in value['states'].values()),
                'BRIDGE_CLIP', 'A Model3D source is static; use a null clip for every state.', stage='bridge')
    else:
        _check_receipt(value)
    return value


def load_profile_document(spec, root):
    """Read the bound profile as data. The 2D engine stays the profile's authority."""
    from rig_errors import safe_path
    record = spec['profile']
    path = (ROOT / 'profiles' / (BUILTIN_PROFILE + '.json') if record['path'] is None
            else safe_path(root, record['path'], exists=True))
    return read_json(path)


def check_profile(spec, profile):
    """Bind a spec to exact profile content and to exactly its animation states."""
    _check_schema(profile, read_json(ROOT / 'profiles/profile.schema.json'), 'BRIDGE_PROFILE')
    names = [state['id'] for state in profile['states']]
    layout = profile['layout']
    require(profile['id'] == spec['profile']['id'] and len(set(names)) == len(names)
            and all(state['frames'] <= layout['columns'] for state in profile['states']),
            'BRIDGE_PROFILE', 'The profile has another id, repeated states or rows wider than its atlas.',
            stage='bridge', expected=spec['profile']['id'], observed=profile['id'])
    require(set(names) == set(spec['states']), 'BRIDGE_STATE_MISMATCH',
            'Map exactly the states that the target profile declares.', stage='bridge',
            expected=names, observed=sorted(spec['states']))
    observed = object_hash(profile)
    require(observed == spec['profile']['sha256'], 'BRIDGE_PROFILE_STALE',
            'The profile differs from the one this spec was written for.', stage='bridge',
            expected=spec['profile']['sha256'], observed=observed)
    margin = spec['framing']['margin_px']
    require(2 * margin < min(layout['cell_width'], layout['cell_height']), 'BRIDGE_MARGIN',
            'The framing margin leaves no room inside the cell.', stage='bridge', observed=margin)
    for state in profile['states']:
        facing = state['id'].rsplit('-', 1)[-1]
        if state.get('motion') != 'directional' or facing not in ('left', 'right'):
            continue
        # Screen direction of the character's +Z forward axis in this view.
        forward = view_basis(spec['states'][state['id']]['view'])[0][2]
        require(forward * (1 if facing == 'right' else -1) > 1e-9, 'BRIDGE_FACING',
                'This view does not show a +Z-forward character facing ' + facing + '.', stage='bridge',
                asset=state['id'], expected=dict(azimuth_deg=VIEWS[facing + '_profile'][0]),
                observed=spec['states'][state['id']]['view'])


def view_basis(view):
    """Return world-space (right, up, toward-camera) unit axes, exact at right angles."""
    def sine_cosine(degrees):
        exact = {0: (0., 1.), 90: (1., 0.), 180: (0., -1.), 270: (-1., 0.)}.get(degrees % 360)
        return exact or (math.sin(math.radians(degrees)), math.cos(math.radians(degrees)))
    sin_a, cos_a = sine_cosine(view['azimuth_deg'])
    sin_e, cos_e = sine_cosine(view['elevation_deg'])
    # Adding zero turns -0.0 into 0.0, so equal documents print the same.
    clean = lambda *axis: [value + 0. for value in axis]
    return (clean(cos_a, 0., -sin_a), clean(-sin_a * sin_e, cos_e, -cos_a * sin_e),
            clean(sin_a * cos_e, sin_e, cos_a * cos_e))


def _dot(left, right):
    return math.fsum(a * b for a, b in zip(left, right))


def _corners(bounds):
    low, high = bounds
    return [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]


def rounded_bounds(low, high):
    """Micrometer bounds, so rounding noise between machines cannot void a review."""
    result = [[round(float(value), 6) + 0. for value in point] for point in (low, high)]
    require(all(math.isfinite(value) and abs(value) <= 1e6 for point in result for value in point)
            and all(a <= b for a, b in zip(*result)), 'BRIDGE_BOUNDS',
            'Bounds must be finite, ordered and within 1000 km.', stage='bridge', observed=result)
    return result


def merge_bounds(items):
    items = list(items)
    return [[min(b[0][axis] for b in items) for axis in range(3)],
            [max(b[1][axis] for b in items) for axis in range(3)]]


def shared_viewport(bounds, views, cell_px, *, margin_px=0, supersample=1):
    """Fit one orthographic camera size around every clip, seen from every view.

    ``bounds`` is the world box of all sampled frames. The world origin (the
    ground pivot) always counts as content and lands on the same pixel in every
    view, so neither the scale nor the ground line can change between states.
    Spare height goes above the character.
    """
    bounds = rounded_bounds(*bounds)
    width, height = cell_px
    points = _corners(bounds) + [[0., 0., 0.]]
    axes = [view_basis(view) for view in views]
    spans = [[_dot(point, basis[axis]) for basis in axes for point in points] for axis in range(3)]
    left, right, bottom, top = min(spans[0]), max(spans[0]), min(spans[1]), max(spans[1])
    require(max(right - left, top - bottom) >= MIN_EXTENT_M, 'BRIDGE_BOUNDS',
            'The source is smaller than one millimeter in every view.', stage='bridge', observed=bounds)
    inner = width - 2 * margin_px, height - 2 * margin_px
    require(min(inner) > 0, 'BRIDGE_MARGIN', 'The framing margin leaves no room inside the cell.', stage='bridge')
    scale = min(size / extent for size, extent in zip(inner, (right - left, top - bottom)) if extent > 0)
    reach = max(map(abs, spans[2]))
    clearance = max(reach * .1, .01)
    return dict(cell_px=[width, height], margin_px=margin_px, supersample=supersample, pixels_per_meter=scale,
                ortho_width_m=width / scale, ortho_height_m=height / scale,
                pivot_px=[width / 2 - scale * (left + right) / 2, height - margin_px + scale * bottom],
                # Leave the clearance on both sides, so nothing lies on a clip plane.
                camera_distance_m=reach + 2 * clearance, near_m=clearance, far_m=2 * reach + 3 * clearance)


def camera_position(view, viewport):
    """World position whose -Z view axis passes through the center of the cell."""
    scale, (width, height) = viewport['pixels_per_meter'], viewport['cell_px']
    offsets = ((width / 2 - viewport['pivot_px'][0]) / scale, (viewport['pivot_px'][1] - height / 2) / scale,
               viewport['camera_distance_m'])
    basis = view_basis(view)
    return [_dot(offsets, [axis[i] for axis in basis]) + 0. for i in range(3)]


def view_matrix(view, viewport):
    """World-to-camera rows for column vectors; the camera looks along local -Z."""
    position = camera_position(view, viewport)
    return [[*axis, 0. - _dot(axis, position)] for axis in view_basis(view)] + [[0., 0., 0., 1.]]


def project(point, view, viewport):
    """Project a world point to cell pixels."""
    right, up, _ = view_basis(view)
    scale, pivot = viewport['pixels_per_meter'], viewport['pivot_px']
    return [pivot[0] + scale * _dot(point, right), pivot[1] - scale * _dot(point, up)]


def pixel_bounds(bounds, view, viewport):
    pixels = [project(point, view, viewport) for point in _corners(bounds)]
    return [min(p[0] for p in pixels), min(p[1] for p in pixels),
            max(p[0] for p in pixels), max(p[1] for p in pixels)]


def sample_times(duration, frames, loop):
    """Uniform instants. A loop omits its end, which repeats the first frame."""
    steps = frames if loop else max(1, frames - 1)
    return [duration * index / steps for index in range(frames)]


def framing_sha256(spec, bounds):
    """Hash everything a framing review covers: the measurement and all but the review."""
    intent = {**spec, 'framing': {key: value for key, value in spec['framing'].items() if key != 'review'}}
    return object_hash(dict(spec=intent, bounds_m=bounds))


def build_plan(spec, profile, measured, *, fixture):
    """Combine measured clips into one reviewed camera; refuse an unreviewed one.

    ``measured`` maps each state to ``bounds`` and ``frames`` (time and root
    offset). A refusal carries the proposed viewport, so it can be reviewed.
    """
    validate(spec)
    check_profile(spec, profile)
    counts = {state['id']: state['frames'] for state in profile['states']}
    require({name: len(item['frames']) for name, item in measured.items()} == counts, 'BRIDGE_FRAMES',
            'Measure every profile state once per frame.', stage='bridge', expected=counts)
    per_state = {name: rounded_bounds(*measured[name]['bounds']) for name in counts}
    bounds = merge_bounds(per_state.values())
    layout, bindings = profile['layout'], spec['states']
    viewport = shared_viewport(bounds, [bindings[name]['view'] for name in counts],
                               [layout['cell_width'], layout['cell_height']],
                               margin_px=spec['framing']['margin_px'], supersample=spec['output']['supersample'])
    framing = framing_sha256(spec, bounds)
    review = spec['framing']['review']
    proposal = dict(framing_sha256=framing, bounds_m=bounds, viewport=viewport)
    require(review['status'] == 'approved', 'BRIDGE_FRAMING_UNREVIEWED',
            'Review the proposed framing, then approve its framing_sha256 in the spec.', stage='bridge',
            expected='approved', observed=dict(status=review['status'], proposal=proposal))
    require(review['framing_sha256'] == framing, 'BRIDGE_FRAMING_STALE',
            'The source, profile or camera changed after this framing was approved.', stage='bridge',
            expected=review['framing_sha256'], observed=dict(proposal=proposal))
    return dict(schema_version=1, kind='bridge-3d-to-2d-plan', id=spec['id'], version=spec['version'],
                spec_sha256=object_hash(spec), framing_sha256=framing,
                source=dict(kind=spec['source']['kind'], sha256=spec['source']['sha256'], fixture=fixture),
                profile=dict(id=profile['id'], sha256=spec['profile']['sha256']), bounds_m=bounds, viewport=viewport,
                resampling=spec['output']['resampling'],
                states=[dict(state=name, clip=bindings[name]['clip'], view=dict(bindings[name]['view']),
                             view_matrix=view_matrix(bindings[name]['view'], viewport),
                             pixel_bounds=pixel_bounds(per_state[name], bindings[name]['view'], viewport),
                             frames=[dict(index=index, **frame) for index, frame in enumerate(measured[name]['frames'])])
                        for name in counts],
                provenance=PROVENANCE, rendered=False)


def build_receipt(plan, frame_sha256):
    """Record the files made from a plan. ``frame_sha256`` lists hashes per state."""
    require({name: len(hashes) for name, hashes in frame_sha256.items()}
            == {row['state']: len(row['frames']) for row in plan['states']},
            'BRIDGE_FRAMES', 'Give one generated frame hash per planned frame.', stage='bridge')
    states = [{**row, 'frames': [{**frame, 'sha256': digest} for frame, digest
                                 in zip(row['frames'], frame_sha256[row['state']])]} for row in plan['states']]
    return validate(dict(schema_version=1, kind='bridge-sprite-sheet-receipt',
                         **{key: plan[key] for key in ('id', 'version', 'spec_sha256', 'framing_sha256', 'source',
                                                       'profile', 'viewport', 'provenance')},
                         states=states, review_status='pending'))


def _close(left, right):
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9)


def _check_receipt(value):
    viewport = value['viewport']
    (width, height), scale, margin = viewport['cell_px'], viewport['pixels_per_meter'], viewport['margin_px']
    require(_close(viewport['ortho_width_m'] * scale, width) and _close(viewport['ortho_height_m'] * scale, height)
            and viewport['near_m'] < viewport['camera_distance_m'] < viewport['far_m'],
            'BRIDGE_VIEWPORT', 'The orthographic size, pixel scale and clip planes disagree.', stage='bridge')
    names = [row['state'] for row in value['states']]
    require(len(set(names)) == len(names), 'BRIDGE_STATE_MISMATCH', 'A receipt lists each state once.', stage='bridge')
    for row in value['states']:
        expected = view_matrix(row['view'], viewport)
        require(all(_close(a, b) for left, right in zip(expected, row['view_matrix']) for a, b in zip(left, right)),
                'BRIDGE_VIEW_MATRIX', 'The view matrix does not match the view and shared viewport.',
                stage='bridge', asset=row['state'], expected=expected)
        x0, y0, x1, y1 = row['pixel_bounds']
        slack = 1e-6
        require(margin - slack <= x0 <= x1 <= width - margin + slack
                and margin - slack <= y0 <= y1 <= height - margin + slack,
                'BRIDGE_PIXEL_BOUNDS', 'Projected content leaves the framed part of the cell.',
                stage='bridge', asset=row['state'], observed=row['pixel_bounds'])
        times = [frame['time'] for frame in row['frames']]
        require([frame['index'] for frame in row['frames']] == list(range(len(times))) and times == sorted(times)
                and (row['clip'] is not None or not any(times)), 'BRIDGE_FRAMES',
                'Frames need consecutive indexes and ordered times; a static state stays at zero.',
                stage='bridge', asset=row['state'])


def validate_receipt(receipt, spec, profile):
    """Check that a receipt covers exactly this spec and profile."""
    validate(spec)
    check_profile(spec, profile)
    validate(receipt)
    require(receipt['spec_sha256'] == object_hash(spec)
            and (receipt['id'], receipt['version']) == (spec['id'], spec['version'])
            and spec['framing']['review']['status'] == 'approved'
            and receipt['framing_sha256'] == spec['framing']['review']['framing_sha256']
            and receipt['profile'] == {key: spec['profile'][key] for key in ('id', 'sha256')}
            and all(receipt['source'][key] == spec['source'][key] for key in ('kind', 'sha256')),
            'BRIDGE_RECEIPT_STALE', 'The receipt was made from another spec, framing, source or profile.', stage='bridge')
    layout = profile['layout']
    expected = [(state['id'], spec['states'][state['id']]['clip'], spec['states'][state['id']]['view'], state['frames'])
                for state in profile['states']]
    require([(row['state'], row['clip'], row['view'], len(row['frames'])) for row in receipt['states']] == expected
            and receipt['viewport']['cell_px'] == [layout['cell_width'], layout['cell_height']]
            and receipt['viewport']['margin_px'] == spec['framing']['margin_px']
            and receipt['viewport']['supersample'] == spec['output']['supersample'],
            'BRIDGE_STATE_MISMATCH', 'The receipt differs from the profile rows, cell or state mapping.', stage='bridge')
    return receipt
