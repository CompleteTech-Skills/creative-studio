"""Offline v1 contracts for carton dielines and timed fold plans.

These checks describe the records and their references. They do not lay out a
blank or evaluate its folds.
"""
import math


def _obj(properties, required=None):
    return {'type': 'object', 'additionalProperties': False, 'properties': properties,
            'required': list(properties if required is None else required)}


def _arr(items, minimum=0, maximum=10000):
    return {'type': 'array', 'items': items, 'minItems': minimum, 'maxItems': maximum}


ID = {'type': 'string', 'minLength': 1, 'maxLength': 128}
NUMBER = {'type': 'number'}
POINT = _arr(NUMBER, 2, 2)
EDGE = _obj({'id': ID, 'classification': {'enum': ['cut', 'crease', 'perforation', 'glue_flap']}})
PANEL = _obj({'id': ID, 'vertices': _arr(POINT, 3, 10000),
              'grain': {'enum': ['interior', 'exterior']}, 'edges': _arr(EDGE, 1, 10000)})
HINGE = _obj({'id': ID, 'parent_panel': ID, 'child_panel': ID, 'hinge_edge': ID,
              'target_fold_rad': {'type': 'number', 'minimum': -math.pi, 'maximum': math.pi}})
SUBSTRATE = _obj({'preset': {'enum': ['sbs_350gsm', 'e_flute', 'b_flute', 'kraft_chipboard']},
                  'caliper_m': {'type': 'number', 'exclusiveMinimum': 0},
                  'min_bend_radius_m': {'type': 'number', 'minimum': 0}})
DIELINE_SCHEMA = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema', '$id': 'packaging-dieline-spec-v1',
    **_obj({'schema_version': {'type': 'integer', 'const': 1},
            'kind': {'const': 'packaging-dieline-spec'}, 'id': ID,
            'panels': _arr(PANEL, 1), 'hinges': _arr(HINGE), 'substrate': SUBSTRATE,
            'bleed_m': {'type': 'number', 'minimum': 0.002}})
}
STEP_HINGE = _obj({'hinge_id': ID, 'angle_rad': {'type': 'number', 'minimum': -math.pi, 'maximum': math.pi}})
STEP = _obj({'step_name': ID, 'hinges': _arr(STEP_HINGE, 1),
             'start_s': {'type': 'number', 'minimum': 0}, 'duration_s': {'type': 'number', 'exclusiveMinimum': 0}})
FOLD_PLAN_SCHEMA = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema', '$id': 'packaging-fold-plan-v1',
    **_obj({'schema_version': {'type': 'integer', 'const': 1},
            'kind': {'const': 'packaging-fold-plan'}, 'id': ID, 'dieline_id': ID,
            'steps': _arr(STEP, 1)})
}
KINDS = ('packaging-dieline-spec', 'packaging-fold-plan')
SCHEMAS = {KINDS[0]: DIELINE_SCHEMA, KINDS[1]: FOLD_PLAN_SCHEMA}


def _fail(message):
    raise ValueError(message)


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(label + ' must be a finite number')
    try:
        result = float(value)
    except (OverflowError, ValueError):
        _fail(label + ' must be a finite number')
    if not math.isfinite(result):
        _fail(label + ' must be a finite number')
    return result


def _schema_check(value, schema, label):
    """Check this deliberately small schema subset without optional packages."""
    def check(item, rule, path):
        prefix = path + ': ' if path else ''
        kind = rule.get('type')
        valid_type = {
            'object': lambda x: isinstance(x, dict),
            'array': lambda x: isinstance(x, list),
            'string': lambda x: isinstance(x, str),
            'number': lambda x: not isinstance(x, bool) and isinstance(x, (int, float)),
            'integer': lambda x: type(x) is int,
        }
        if kind is not None and (kind not in valid_type or not valid_type[kind](item)):
            _fail(f'{label}: {prefix}must be {kind}')
        if 'const' in rule and item != rule['const']:
            _fail(f'{label}: {prefix}must equal {rule["const"]!r}')
        if 'enum' in rule and item not in rule['enum']:
            _fail(f'{label}: {prefix}has an unsupported value')
        for bound in ('minimum', 'maximum', 'exclusiveMinimum'):
            if bound in rule and isinstance(item, (int, float)) and not isinstance(item, bool):
                limit = rule[bound]
                if (bound == 'minimum' and item < limit or bound == 'maximum' and item > limit or
                        bound == 'exclusiveMinimum' and item <= limit):
                    _fail(f'{label}: {prefix}violates {bound} {limit}')
        if kind == 'string':
            if len(item) < rule.get('minLength', 0) or len(item) > rule.get('maxLength', float('inf')):
                _fail(f'{label}: {prefix}has invalid length')
        elif kind == 'array':
            if len(item) < rule.get('minItems', 0) or len(item) > rule.get('maxItems', float('inf')):
                _fail(f'{label}: {prefix}has invalid item count')
            for index, child in enumerate(item):
                check(child, rule['items'], f'{path}/{index}')
        elif kind == 'object':
            missing = [key for key in rule.get('required', ()) if key not in item]
            if missing:
                _fail(f'{label}: {prefix}missing required property {missing[0]}')
            properties = rule.get('properties', {})
            if rule.get('additionalProperties') is False:
                extra = sorted(set(item) - set(properties))
                if extra:
                    _fail(f'{label}: {prefix}unknown property {extra[0]}')
            for key, child_rule in properties.items():
                if key in item:
                    check(item[key], child_rule, f'{path}/{key}')

    check(value, schema, '')


def validate_dieline(value):
    """Validate a dieline record, raising ValueError on structural or semantic errors."""
    _schema_check(value, DIELINE_SCHEMA, 'invalid dieline')
    if not isinstance(value, dict):
        _fail('dieline must be an object')
    if type(value.get('schema_version')) is not int or value['schema_version'] != 1:
        _fail('schema_version must be integer 1')
    panels = value.get('panels')
    if not isinstance(panels, list) or not panels:
        _fail('dieline requires at least one panel')
    panel_ids, edge_ids, edge_classes, hinges = set(), set(), {}, {}
    for panel in panels:
        if not isinstance(panel, dict): _fail('panel must be an object')
        ident = panel.get('id')
        if not isinstance(ident, str) or not ident: _fail('panel id must be a nonempty string')
        if ident in panel_ids: _fail('panel IDs must be unique')
        panel_ids.add(ident)
        points = panel.get('vertices')
        if not isinstance(points, list) or len(points) < 3: _fail('panel requires at least three vertices')
        clean = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2: _fail('vertices must be 2D points')
            clean.append((_finite_number(point[0], 'vertex coordinate'), _finite_number(point[1], 'vertex coordinate')))
        area2 = sum(x1*y2-x2*y1 for (x1,y1),(x2,y2) in zip(clean, clean[1:]+clean[:1]))
        if not math.isfinite(area2) or area2 <= 0: _fail('panel vertices must have counterclockwise winding and nonzero area')
        if panel.get('grain') not in ('interior', 'exterior'): _fail('grain must be interior or exterior')
        edges = panel.get('edges')
        if not isinstance(edges, list): _fail('panel edges must be a list')
        for edge in edges:
            if not isinstance(edge, dict) or edge.get('classification') not in ('cut','crease','perforation','glue_flap'):
                _fail('edge classification is invalid')
            edge_id = edge.get('id')
            if not isinstance(edge_id, str) or not edge_id: _fail('edge id must be a nonempty string')
            if edge_id in edge_ids: _fail('edge IDs must be unique')
            edge_ids.add(edge_id)
            edge_classes[edge_id] = edge['classification']
    roots, parent_of = set(), {}
    for hinge in value.get('hinges', []):
        if not isinstance(hinge, dict): _fail('hinge must be an object')
        hid, parent, child, edge = (hinge.get(k) for k in ('id','parent_panel','child_panel','hinge_edge'))
        if not all(isinstance(x, str) and x for x in (hid,parent,child,edge)): _fail('hinge references must be nonempty strings')
        if hid in hinges: _fail('hinge IDs must be unique')
        if parent not in panel_ids or child not in panel_ids: _fail('hinge references an unknown panel')
        if parent == child: _fail('hinge parent and child must differ')
        if edge not in edge_ids: _fail('hinge references an unknown edge')
        if edge_classes[edge] != 'crease': _fail('hinge edge must be classified as crease')
        angle = _finite_number(hinge.get('target_fold_rad'), 'target_fold_rad')
        if not -math.pi <= angle <= math.pi: _fail('target_fold_rad must be within [-pi, pi]')
        if child in parent_of: _fail('each child panel must have exactly one parent')
        parent_of[child] = parent
        hinges[hid] = hinge
    if len(panel_ids) > 1 and len(parent_of) != len(panel_ids)-1:
        _fail('hinges must form a connected tree with one root')
    for panel_id in panel_ids:
        seen, current = set(), panel_id
        while current in parent_of:
            if current in seen: _fail('cycle in hinge parent graph')
            seen.add(current)
            current = parent_of[current]
    substrate = value.get('substrate')
    if not isinstance(substrate, dict): _fail('substrate must be an object')
    if substrate.get('preset') not in ('sbs_350gsm','e_flute','b_flute','kraft_chipboard'):
        _fail('unknown substrate preset')
    if _finite_number(substrate.get('caliper_m'), 'caliper_m') <= 0: _fail('caliper_m must be positive')
    if _finite_number(substrate.get('min_bend_radius_m'), 'min_bend_radius_m') < 0: _fail('min_bend_radius_m must be nonnegative')
    bleed = _finite_number(value.get('bleed_m'), 'bleed_m')
    if bleed < .002: _fail('bleed_m must be at least 0.002')
    return value


def validate_fold_plan(value, dieline=None):
    """Validate a fold plan and, when given, resolve it against its dieline."""
    _schema_check(value, FOLD_PLAN_SCHEMA, 'invalid fold plan')
    if not isinstance(value, dict): _fail('fold plan must be an object')
    if type(value.get('schema_version')) is not int or value['schema_version'] != 1: _fail('schema_version must be integer 1')
    steps = value.get('steps')
    if not isinstance(steps, list) or not steps: _fail('fold plan requires at least one step')
    known = None
    if dieline is not None:
        validate_dieline(dieline)
        if value.get('dieline_id') != dieline.get('id'): _fail('fold plan dieline_id does not match dieline id')
        known = {h['id'] for h in dieline.get('hinges', [])}
    names, last_start, last_end = set(), -1.0, 0.0
    for step in steps:
        if not isinstance(step, dict): _fail('step must be an object')
        name = step.get('step_name')
        if not isinstance(name, str) or not name or name in names: _fail('step names must be nonempty and unique')
        names.add(name)
        start = _finite_number(step.get('start_s'), 'start_s')
        duration = _finite_number(step.get('duration_s'), 'duration_s')
        if start < 0 or duration <= 0: _fail('step start must be nonnegative and duration positive')
        if start < last_start or start < last_end: _fail('steps must be ordered and may not overlap')
        last_start, last_end = start, start + duration
        if not math.isfinite(last_end): _fail('step end time must be finite')
        seen = set()
        for target in step.get('hinges', []):
            hid = target.get('hinge_id')
            angle = _finite_number(target.get('angle_rad'), 'angle_rad')
            if hid in seen: _fail('hinge may appear only once per step')
            seen.add(hid)
            if known is not None and hid not in known: _fail('step references an unknown hinge')
            if not -math.pi <= angle <= math.pi: _fail('angle_rad must be within [-pi, pi]')
    return value


def validate_document(record, related=None):
    """Validate either v1 document, optionally resolving references to the other."""
    if not isinstance(record, dict): _fail('document must be an object')
    kind = record.get('kind')
    if kind == KINDS[0]:
        validate_dieline(record)
        if related is not None:
            if not isinstance(related, dict) or related.get('kind') != KINDS[1]:
                _fail('related document must be a fold plan')
            validate_fold_plan(related, record)
    elif kind == KINDS[1]:
        validate_fold_plan(record, related)
    else:
        _fail('unknown packaging document kind')
    return kind
