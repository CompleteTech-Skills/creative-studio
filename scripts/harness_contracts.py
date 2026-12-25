"""Circuit board assembly and wire harness v1 contracts; importing them loads only the standard library.

"Harness" means a wire harness here, not a test or agent harness. Validation checks shape, bounds and
internal consistency. It routes no wire, builds no board and compares no parts for overlaps.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math

from camera3d_contracts import ID, PATH, SHA, VERSION as SEMVER, arr, enum, integer, nullable, obj, portable_path
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
STAGE = 'harness'
ASSEMBLY, HARNESS = KINDS = ('pcb-assembly-spec', 'wire-harness-spec')
SIDES = ('top', 'bottom')
SOLDERMASKS = ('green', 'black', 'blue', 'red', 'white', 'yellow', 'purple')
COMPONENT_TYPES = ('ic', 'capacitor', 'resistor', 'inductor', 'transistor', 'diode', 'module', 'mechanical', 'other')
MOUNTINGS = ('surface', 'through_hole')
BODY_SHAPES = ('box', 'cylinder')
AIRFLOWS = ('natural', 'forced')
NUMBERINGS = ('along_rows', 'across_rows')
ROW_PLACES = ('above', 'below', 'farther_from_exit', 'nearer_to_exit')
KEY_SIDES = ('above', 'below', 'none')
GUIDE_TYPES = ('clip', 'grommet')
OPENINGS = ('round', 'slot')
SECTIONS = ('bundle', 'ribbon')
DIRECTIONS = ('with_axis', 'against_axis')
FIRST_WIRE_SIDES = ('plus_across', 'minus_across')
# Letter codes of IEC 60757 for colors, with the sRGB color that drawings and models show for them.
COLORS = dict(BK='#1a1a1a', BN='#7a4a21', RD='#c8201e', OG='#ee7a1a', YE='#f4d21f', GN='#1f8a3b', BU='#1f5fbf',
              VT='#7b3fa0', GY='#8c8c8c', WH='#f2f2f2', PK='#f08cb0', GD='#c9a227', TQ='#2ab5b0', SR='#c0c0c0')
AWG = (14, 30)
# Outer diameter in millimeters of stranded UL 1007 wire (PVC, 300 V): the greatest one in a maker's table.
_UL1007_MM = {14: 2.79, 16: 2.34, 18: 2.08, 20: 1.75, 22: 1.57, 24: 1.42, 26: 1.30, 28: 1.19, 30: 1.12}
# The bend radius of a wire is at least 4 times its outer diameter, that of a whole run 3 times its thickness.
WIRE_BEND, RUN_BEND = 4, 3
LIMITS = dict(boards=16, outline_points=512, mounting_holes=64, components=2048, connectors=256, heatsinks=64,
              cooled_components=16, assemblies=16, keepouts=1024, guides=256, wire_types=64, runs=256, passes=32,
              wires_per_run=256, wires=2048, pin_columns=128, pin_rows=16, fins=500,
              board_coordinate_m=2, coordinate_m=10, board_thickness_m=.01, hole_diameter_m=.05, part_height_m=.2,
              keepout_margin_m=.05, housing_m=.5, pitch_m=.05, straight_m=.1, base_m=.5, plate_m=.05, fin_height_m=.2,
              interface_gap_m=.01, wire_diameter_m=.02, bend_radius_m=.5, run_width_m=.2, clearance_m=.05,
              opening_m=.3, slack_factor=4, power_w=5000, air_speed_m_s=100, extensions=32, linked_records=256,
              record_bytes=4 * 1024 ** 2, file_bytes=256 * 1024 ** 2, total_bytes=1024 ** 3)
MINIMUMS = dict(board_thickness_m=5e-5, edge_m=1e-4, hole_diameter_m=1e-4, part_m=5e-5, pitch_m=1e-4, fins=2,
                fin_gap_m=1e-4, slack_factor=1)
# Greatest wire bend radius, as a multiple of the outer diameter. More is almost always a mix of units.
LARGEST_WIRE_BEND = 100
# How far a direction may be from length 1, and the cosine of two that must be square to each other from 0.
UNIT_TOLERANCE = 1e-5
# How far the housing of a connector may stay away from the box around its board.
REACH_M = .001
# Sums of decimals can round past a limit that they meet exactly.
ROUNDING = 1e-9
AXES = dict(unit='meter', axes='right-handed-x-right-y-up-z-forward')
CONNECTOR = dict(exit='the-way-the-wires-leave',
                 pins='seen-with-the-exit-toward-the-viewer-and-pin_direction-to-the-right')
# Every record repeats its block, so a reader never has to guess a unit, a side or a sign.
CONVENTIONS = {
    ASSEMBLY: dict(AXES, angles='degree', temperatures='celsius', gravity='along-minus-y-of-the-outermost-record',
                   board='top-face-at-y-0-material-below-it', outline='x-z-points-clockwise-seen-from-above',
                   turn='right-handed-about-plus-y-of-the-board-for-both-sides',
                   heights='away-from-the-bare-face-that-carries-the-part', fins='run-along-the-z-of-the-heatsink',
                   connectors=CONNECTOR),
    HARNESS: dict(AXES, bend_radius='on-the-inner-side-of-the-bend-not-at-the-center-line',
                  clearance='between-outer-surfaces',
                  slack='least-center-line-length-over-the-straight-lines-from-start-through-the-guides-to-end',
                  ribbon='wires-in-order-across-it-and-it-bends-only-about-its-width-unless-a-field-says-otherwise',
                  connectors=CONNECTOR)}


@lru_cache(maxsize=1)
def _definitions():
    def described(schema, meaning):
        return dict(schema, description=meaning)

    def number(low, high, meaning=None):
        return dict(type='number', minimum=low, maximum=high, **({'description': meaning} if meaning else {}))

    def above(low, high, meaning):
        return dict(type='number', exclusiveMinimum=low, maximum=high, description=meaning)

    def file(limit):
        return obj(dict(path=PATH, sha256=SHA, bytes=integer(1, LIMITS[limit])))

    def points(limit, size, meaning):
        return described(arr(number(-LIMITS[limit], LIMITS[limit]), size, size), meaning)

    def unit(meaning):
        return described(arr(number(-1 - UNIT_TOLERANCE, 1 + UNIT_TOLERANCE), 3, 3), meaning + ' Length 1.')

    def document(kind, fields):
        fields = dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': kind}, id=ID, version=SEMVER,
                      conventions={'const': CONVENTIONS[kind]}, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        extensions = arr(obj(dict(namespace=ID, payload=file('file_bytes'))), 0, LIMITS['extensions'])
        return obj(dict(fields, extensions=extensions), fields)

    def listed(name, item, minimum=0, limit=None):
        return arr(obj(item), minimum, LIMITS[limit or name])

    def pose(limit, what):
        return dict(origin_m=points(limit, 3, f'Where the origin of {what} is.'),
                    up=unit(f'Where the +Y of {what} points.'), forward=unit(f'Where the +Z of {what} points.'))

    part, height = MINIMUMS['part_m'], LIMITS['part_height_m']
    flat = points('board_coordinate_m', 2, 'x and z on the board.')
    turn = number(-180, 180, 'Turn about +Y of the board, from +Z toward +X.')
    deepest = -LIMITS['board_thickness_m'] - LIMITS['keepout_margin_m']
    keepout = obj(dict(
        margin_m=number(0, LIMITS['keepout_margin_m'], 'Kept free on all four sides of the part.'),
        bottom_m=number(deepest, height, 'Height where the kept space starts. Negative reaches into the board and '
                                         'through it, for the leads of a part.'),
        top_m=number(0, height + LIMITS['keepout_margin_m'], 'Height where the kept space ends.')))
    connector = dict(
        exit=unit('The way the wires leave the plug.'),
        pin_direction=unit('From pin 1 along its row.'),
        pins=obj(dict(
            columns=described(integer(1, LIMITS['pin_columns']), 'Pins in a row.'),
            rows=integer(1, LIMITS['pin_rows']),
            pitch_m=number(MINIMUMS['pitch_m'], LIMITS['pitch_m'], 'Between two pins of a row.'),
            row_pitch_m=described(nullable(number(MINIMUMS['pitch_m'], LIMITS['pitch_m'])),
                                  'Between two rows. Null for one row.'),
            second_row=described(nullable(enum(*ROW_PLACES)), 'Where row 2 lies from row 1. Null for one row.'),
            numbering=described(enum(*NUMBERINGS), 'along_rows counts a row to its end first. across_rows counts '
                                                   'a column first, as on ribbon cable headers.'))),
        key_side=described(enum(*KEY_SIDES), 'Side of the slot or rib that keeps the plug from turning over.'),
        housing_size_m=described(arr(number(part, LIMITS['housing_m']), 3, 3), 'Outer size of header and plug '
                                 'together: along pin_direction, across it, and back from the exit plane.'),
        housing_offset_m=described(arr(number(-LIMITS['housing_m'], LIMITS['housing_m']), 2, 2), 'From origin_m to '
                                   'the middle of the housing: along pin_direction, then above it.'),
        straight_m=number(0, LIMITS['straight_m'], 'Least straight length of the wires in front of the exit plane.'))
    origin = 'Middle of the field of wires in the plane where they leave the plug.'
    thermal = obj(dict(
        power_w=number(0, LIMITS['power_w'], 'Heat that the part gives off.'),
        junction_to_case_c_per_w=number(0, 1000, 'Junction to the face that a heatsink touches.'),
        max_junction_c=number(0, 300)))
    environment = obj(dict(
        ambient_c=number(-100, 200, 'Air temperature away from the parts.'), airflow=enum(*AIRFLOWS),
        air_speed_m_s=described(nullable(above(0, LIMITS['air_speed_m_s'], 'Air speed in front of the fins, along '
                                                                           'them.')), 'Null for natural airflow.')))
    end = obj(dict(assembly=described(nullable(ID), 'One of assemblies, or null for a connector of this record.'),
                   connector=ID))
    return {
        ASSEMBLY: document(ASSEMBLY, dict(
            environment=described(nullable(environment), 'Null when no part has thermal data.'),
            boards=listed('boards', dict(
                id=ID, **pose('board_coordinate_m', 'the board'),
                outline_m=described(arr(flat, 3, LIMITS['outline_points']), 'Clockwise as seen from above.'),
                thickness_m=number(MINIMUMS['board_thickness_m'], LIMITS['board_thickness_m']),
                soldermask=enum(*SOLDERMASKS),
                mounting_holes=listed('mounting_holes', dict(
                    id=ID, center_m=flat,
                    diameter_m=number(MINIMUMS['hole_diameter_m'], LIMITS['hole_diameter_m'], 'Finished hole.'),
                    keepout_diameter_m=number(MINIMUMS['hole_diameter_m'], 2 * LIMITS['hole_diameter_m'], 'Kept free '
                                              'on both faces for the screw head, washer or post.')))), 1),
            components=listed('components', dict(
                id=ID, board=ID, side=enum(*SIDES), type=enum(*COMPONENT_TYPES), mounting=enum(*MOUNTINGS),
                center_m=flat, turn_deg=turn,
                body=obj(dict(
                    shape=enum(*BODY_SHAPES),
                    size_m=described(arr(number(part, LIMITS['board_coordinate_m']), 2, 2), 'Along x and z of the '
                                     'part before its turn. Two equal diameters for a cylinder.'),
                    bottom_m=number(0, height, 'Height of the lower end of the body.'),
                    top_m=above(0, height, 'Height of the upper end of the body.'))),
                keepout=keepout, thermal=described(nullable(thermal), 'Null when it gives off no heat worth '
                                                                      'counting.'))),
            connectors=listed('connectors', dict(
                id=ID, board=ID, origin_m=points('board_coordinate_m', 3, origin), **connector)),
            heatsinks=listed('heatsinks', dict(
                id=ID, center_m=flat, turn_deg=turn,
                base_size_m=described(arr(number(.001, LIMITS['base_m']), 2, 2), 'Across the fins, along the fins.'),
                base_bottom_m=number(0, height, 'Height of the face that touches the parts.'),
                base_thickness_m=number(1e-4, LIMITS['plate_m']),
                fins=obj(dict(
                    count=described(integer(MINIMUMS['fins'], LIMITS['fins']), 'The outer two are flush with '
                                    'the base.'),
                    thickness_m=number(part, LIMITS['plate_m']),
                    height_m=number(1e-4, LIMITS['fin_height_m'], 'From the base to the tip.'))),
                conductivity_w_per_m_k=number(1, 3000),
                emissivity=above(0, 1, 'Of the outer surface, for heat radiation.'),
                cools=arr(obj(dict(component=ID, interface_c_per_w=number(0, 100, 'Thermal pad or paste.'))), 1,
                          LIMITS['cooled_components']),
                keepout=keepout)))),
        HARNESS: document(HARNESS, dict(
            assemblies=listed('assemblies', dict(id=ID, assembly=file('record_bytes'),
                                                 **pose('coordinate_m', 'the assembly'))),
            connectors=listed('connectors', dict(id=ID, origin_m=points('coordinate_m', 3, origin), **connector)),
            keepouts=listed('keepouts', dict(id=ID, minimum_m=points('coordinate_m', 3, 'Lowest corner.'),
                                             maximum_m=points('coordinate_m', 3, 'Highest corner.'))),
            guides=listed('guides', dict(
                id=ID, type=enum(*GUIDE_TYPES), origin_m=points('coordinate_m', 3, 'Middle of the opening.'),
                axis=unit('Straight through the opening, either way.'),
                across=described(nullable(unit('Square to axis.')), 'Direction that the wires of a ribbon are '
                                                                    'lined up in. Null when no ribbon passes.'),
                opening=obj(dict(shape=enum(*OPENINGS), size_m=described(
                    arr(number(MINIMUMS['hole_diameter_m'], LIMITS['opening_m']), 2, 2),
                    'Inner size along across, then square to it. Two equal diameters when round.'))),
                length_m=number(0, LIMITS['straight_m'], 'A run is straight for this length, half on each side.'))),
            wire_types=listed('wire_types', dict(
                id=ID, awg=integer(*AWG),
                outer_diameter_m=number(MINIMUMS['part_m'], LIMITS['wire_diameter_m'], 'With insulation.'),
                min_bend_radius_m=number(0, LIMITS['bend_radius_m'], 'On the inner side of the bend.')), 1),
            runs=listed('runs', dict(
                id=ID, start=end, end=end,
                section=obj(dict(
                    shape=enum(*SECTIONS),
                    width_m=number(MINIMUMS['part_m'], LIMITS['run_width_m'], 'Outer size, sleeve included.'),
                    thickness_m=number(MINIMUMS['part_m'], LIMITS['run_width_m'], 'The same as width_m for a '
                                                                                  'bundle.'))),
                min_bend_radius_m=number(0, LIMITS['bend_radius_m'], 'On the inner side of the bend.'),
                clearance_m=number(0, LIMITS['clearance_m'], 'Least distance from everything the run may not touch.'),
                slack_factor=number(MINIMUMS['slack_factor'], LIMITS['slack_factor'], 'Least length over the '
                                    'straight lines from start through the guides to end. 1.05 adds 5 %.'),
                passes=arr(obj(dict(guide=ID, direction=enum(*DIRECTIONS), first_wire_side=described(
                    nullable(enum(*FIRST_WIRE_SIDES)), 'Edge of the ribbon with its first wire. Null for a '
                                                       'bundle.'))), 0, LIMITS['passes']),
                wires=arr(obj(dict(
                    id=ID, wire_type=ID, color=enum(*COLORS), stripe=nullable(enum(*COLORS)),
                    start_pin=integer(1, LIMITS['pin_columns'] * LIMITS['pin_rows']),
                    end_pin=integer(1, LIMITS['pin_columns'] * LIMITS['pin_rows']))), 1, LIMITS['wires_per_run'])),
                1)))}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
        'description': 'Structural validation only; runtime checks directions, outlines, references, pins, bend radii, '
                       'openings and files.',
        **deepcopy(document)} for kind, document in _definitions().items()}


def file_references(value):
    """Return (location, record) for each file a structurally valid document declares."""
    return [(f'/{listed}/{index}/{field}', item[field])
            for listed, field in (('assemblies', 'assembly'), ('extensions', 'payload'))
            for index, item in enumerate(value.get(listed, []))]


# Vectors

def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _scaled(vector, factor):
    return tuple(part * factor for part in vector)


def _sum(*vectors):
    return tuple(map(sum, zip(*vectors)))


def _square(first, second):
    """Return both directions with length 1 exactly, the second one made square to the first."""
    first = _scaled(first, 1 / math.hypot(*first))
    second = _sum(second, _scaled(first, -_dot(first, second)))
    return first, _scaled(second, 1 / math.hypot(*second))


# What the records mean in numbers, for the steps that use them

def conductor_diameter_m(awg):
    """Return the diameter of a solid conductor, by the definition of the American wire gauge."""
    return .000127 * 92 ** ((36 - awg) / 39)


def wire_lookup(awg):
    """Return the usual sizes of stranded UL 1007 wire. Odd gauges have those of the next thicker even one."""
    _check(type(awg) is int and AWG[0] <= awg <= AWG[1], 'GAUGE', 'Only AWG 14 to 30 have an entry.', 'awg',
           expected=dict(minimum=AWG[0], maximum=AWG[1]))
    outer = round(_UL1007_MM[awg - awg % 2] / 1000, 7)
    return dict(awg=awg, outer_diameter_m=outer, min_bend_radius_m=round(WIRE_BEND * outer, 7))


def bundle_diameter_m(diameters):
    """Estimate the diameter of a round bundle of loose wires. For equal wires it is never too small."""
    largest = sorted(diameters)[-2:]
    return max(sum(largest), 1.25 * math.hypot(*diameters)) if len(diameters) > 1 else largest[0]


def fin_gap_m(heatsink):
    """Return the free width between two fins."""
    count, thickness = heatsink['fins']['count'], heatsink['fins']['thickness_m']
    return (heatsink['base_size_m'][0] - count * thickness) / (count - 1)


def place(pose, point):
    """Turn a point of a board into its assembly, or a point of an assembly into the harness."""
    return _sum(pose['origin_m'], place_direction(pose, point))


def place_direction(pose, direction):
    """Like place, for a direction."""
    up, forward = _square(pose['up'], pose['forward'])
    return _sum(*(_scaled(axis, part) for axis, part in zip((_cross(up, forward), up, forward), direction)))


def connector_axes(connector):
    """Return pin_direction, above and exit. They are square to each other and right-handed in this order."""
    leave, along = _square(connector['exit'], connector['pin_direction'])
    return along, _cross(leave, along), leave


def pin_place(connector, pin):
    """Return (row, column) of a pin, both from 0."""
    pins = connector['pins']
    if pins['numbering'] == 'along_rows':
        return divmod(pin - 1, pins['columns'])
    column, row = divmod(pin - 1, pins['rows'])
    return row, column


def wire_exit(connector, pin):
    """Return the point of the exit plane where the wire of a pin leaves, in the coordinates of the connector."""
    pins, (along, above, _), (row, column) = connector['pins'], connector_axes(connector), pin_place(connector, pin)
    side = {'above': 1, 'below': -1}.get(pins['second_row'], 0)  # Rows behind each other leave at one height.
    return _sum(connector['origin_m'], _scaled(along, (column - (pins['columns'] - 1) / 2) * pins['pitch_m']),
                _scaled(above, side * (row - (pins['rows'] - 1) / 2) * (pins['row_pitch_m'] or 0)))


def _box(axes, center, size):
    return dict(center_m=center, axes=axes, size_m=tuple(size))


def housing_box(connector):
    """Return the box around the housing of a connector, see keepout_boxes."""
    axes, size = connector_axes(connector), connector['housing_size_m']
    middle = (*connector['housing_offset_m'], -size[2] / 2)
    return _box(axes, _sum(connector['origin_m'], *map(_scaled, axes, middle)), size)


def box_corners(box):
    """Return the eight corners of a box."""
    return [_sum(box['center_m'], *(_scaled(axis, size * sign / 2) for axis, size, sign in
                                    zip(box['axes'], box['size_m'], (i, j, k))))
            for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]


def _part_box(part, side, thickness, size):
    """Return the kept space of a component or a heatsink, in the coordinates of its board."""
    angle, keep = math.radians(part['turn_deg']), part['keepout']
    sine, cosine = math.sin(angle), math.cos(angle)
    # Heights count away from the face that carries the part.
    low, high = keep['bottom_m'], keep['top_m']
    middle = (low + high) / 2 if side == 'top' else -thickness - (low + high) / 2
    return _box(((cosine, 0., -sine), (0., 1., 0.), (sine, 0., cosine)),
                (part['center_m'][0], middle, part['center_m'][1]),
                (size[0] + 2 * keep['margin_m'], high - low, size[1] + 2 * keep['margin_m']))


def keepout_boxes(assembly):
    """Return the kept space of every component, heatsink and connector of a valid assembly.

    Each box has the ID of its part, the ID of its board, center_m, three axes and the whole size_m along
    them, all in the coordinates of the assembly. Boards and mounting holes are not in the list.
    """
    boards = {board['id']: board for board in assembly['boards']}
    components, boxes = {item['id']: item for item in assembly['components']}, []
    for item in assembly['components']:
        boxes.append((item['id'], item['board'], _part_box(item, item['side'], boards[item['board']]['thickness_m'],
                                                           item['body']['size_m'])))
    for item in assembly['heatsinks']:
        cooled = components[item['cools'][0]['component']]
        boxes.append((item['id'], cooled['board'], _part_box(
            item, cooled['side'], boards[cooled['board']]['thickness_m'], item['base_size_m'])))
    boxes += [(item['id'], item['board'], housing_box(item)) for item in assembly['connectors']]
    return [dict(id=name, board=board, center_m=place(boards[board], box['center_m']),
                 axes=tuple(place_direction(boards[board], axis) for axis in box['axes']), size_m=box['size_m'])
            for name, board, box in boxes]


def center_line_radius_m(run):
    """Return the least bend radius of the center line, which is what a curve through the run is checked with."""
    return run['min_bend_radius_m'] + run['section']['thickness_m'] / 2


def run_distance_m(first, second):
    """Return the least distance between the outer surfaces of two runs.

    Runs that share a guide or a connector may touch, because they are strapped or plugged in together.
    """
    shared = {item['guide'] for item in first['passes']} & {item['guide'] for item in second['passes']}
    if shared or any(first[a] == second[b] for a in ('start', 'end') for b in ('start', 'end')):
        return 0
    return max(first['clearance_m'], second['clearance_m'])


def netlist(harness):
    """Return one entry for each wire: its run, wire type, colors and (assembly, connector, pin) at both ends."""
    return [dict(wire=wire['id'], run=run['id'], wire_type=wire['wire_type'], color=wire['color'],
                 stripe=wire['stripe'], **{side: (run[side]['assembly'], run[side]['connector'], wire[side + '_pin'])
                                           for side in ('start', 'end')})
            for run in harness['runs'] for wire in run['wires']]


def _connector(harness, assemblies, end):
    """Return the connector of one end of a run, with its position and directions in the harness."""
    if end['assembly'] is None:
        return next(item for item in harness['connectors'] if item['id'] == end['connector'])
    assembly = assemblies[end['assembly']]
    found = next(item for item in assembly['connectors'] if item['id'] == end['connector'])
    board = next(item for item in assembly['boards'] if item['id'] == found['board'])
    outer = next(item for item in harness['assemblies'] if item['id'] == end['assembly'])
    return dict(found, origin_m=place(outer, place(board, found['origin_m'])),
                **{name: place_direction(outer, place_direction(board, found[name]))
                   for name in ('exit', 'pin_direction')})


def run_frames(harness, assemblies, run):
    """Return where the center line of a run has to pass: at its start, in each guide and at its end.

    assemblies maps the IDs in the harness to valid assembly records. Each frame has point_m, the
    direction of travel, straight_m before and after the point, and across: for a ribbon the
    direction from its first to its last wire, otherwise None. All are in the harness coordinates.
    """
    ribbon, frames = run['section']['shape'] == 'ribbon', []
    guides = {item['id']: item for item in harness['guides']}

    def end(side, sign):
        connector = _connector(harness, assemblies, run[side])
        along, _, leave = connector_axes(connector)
        first, last = (pin_place(connector, run['wires'][index][side + '_pin'])[1] for index in (0, -1))
        straight = connector['straight_m']
        frames.append(dict(point_m=tuple(connector['origin_m']), direction=_scaled(leave, sign),
                           across=_scaled(along, 1 if last > first else -1) if ribbon else None,
                           straight_m=(0, straight) if side == 'start' else (straight, 0)))

    end('start', 1)
    for item in run['passes']:
        guide = guides[item['guide']]
        axis, across = _square(guide['axis'], guide['across']) if ribbon else (_scaled(
            guide['axis'], 1 / math.hypot(*guide['axis'])), None)
        frames.append(dict(point_m=tuple(guide['origin_m']),
                           direction=_scaled(axis, 1 if item['direction'] == 'with_axis' else -1),
                           across=across and _scaled(across, 1 if item['first_wire_side'] == 'minus_across' else -1),
                           straight_m=(guide['length_m'] / 2,) * 2))
    end('end', -1)
    return frames


def taut_length_m(frames):
    """Return the length of the straight lines through the points of run_frames, which slack_factor multiplies."""
    return sum(math.dist(a['point_m'], b['point_m']) for a, b in zip(frames, frames[1:]))


# Checks

def _check(condition, code, message, where, **details):
    require(condition, 'HARNESS_' + code, message, asset=where, stage=STAGE, **details)


def _unique(items, where, seen=None):
    seen = set() if seen is None else seen
    for index, item in enumerate(items):
        _check(item['id'] not in seen, 'DUPLICATE', 'This name is already used.', f'{where}/{index}/id')
        seen.add(item['id'])


def _known(name, names, where):
    _check(name in names, 'REFERENCE', 'The record has no item with this name.', where)


def _directions(item, names, where):
    """Check that directions have the length 1 and that two of them are square to each other."""
    for name in names:
        _check(abs(math.hypot(*item[name]) - 1) <= UNIT_TOLERANCE, 'DIRECTION', 'A direction needs a length of 1.',
               f'{where}/{name}')
    if len(names) == 2:
        _check(abs(_dot(item[names[0]], item[names[1]])) <= UNIT_TOLERANCE * 1.0001, 'DIRECTION',
               f'This direction has to be square to {names[0]}.', f'{where}/{names[1]}')


def _side(start, end, point):
    """Twice the area of a triangle, positive where the outline has its board."""
    return (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0])


def _distance(point, start, end):
    """Distance of a point from an edge."""
    along = [b - a for a, b in zip(start, end)]
    part = min(max(sum((p - a) * d for p, a, d in zip(point, start, along)) / _dot(along, along), 0), 1)
    return math.dist(point, [a + part * d for a, d in zip(start, along)])


def _inside(point, edges):
    """Even-odd rule."""
    inside = False
    for (ax, ay), (bx, by) in edges:
        if (ay > point[1]) != (by > point[1]) and point[0] < ax + (point[1] - ay) / (by - ay) * (bx - ax):
            inside = not inside
    return inside


def _outline(board, where):
    """Check that an outline is simple and has one known orientation; return its edges."""
    points, least = board['outline_m'], MINIMUMS['edge_m'] - ROUNDING
    edges, count = list(zip(points, points[1:] + points[:1])), len(points)
    for index, (start, end) in enumerate(edges):
        _check(math.dist(start, end) >= least, 'OUTLINE', 'An edge is too short. The last point must not repeat the '
               'first.', f'{where}/outline_m/{index}', expected=dict(minimum_m=MINIMUMS['edge_m']))
    for first, (a, b) in enumerate(edges):
        # The next edge must not run back over this one.
        after = edges[(first + 1) % count][1]
        _check(_distance(after, a, b) >= least and _distance(a, b, after) >= least, 'OUTLINE',
               'Two neighboring edges fold back onto each other.', f'{where}/outline_m/{(first + 1) % count}')
        for second in range(first + 2, count - (first == 0)):
            c, d = edges[second]
            if (min(a[0], b[0]) - max(c[0], d[0]) > least or min(c[0], d[0]) - max(a[0], b[0]) > least
                    or min(a[1], b[1]) - max(c[1], d[1]) > least or min(c[1], d[1]) - max(a[1], b[1]) > least):
                continue
            crossing = ((_side(a, b, c) > 0) != (_side(a, b, d) > 0)) and ((_side(c, d, a) > 0) != (_side(c, d, b) > 0))
            near = min(_distance(c, a, b), _distance(d, a, b), _distance(a, c, d), _distance(b, c, d))
            _check(not crossing and near >= least, 'OUTLINE', 'Two edges cross, touch or come too close.',
                   f'{where}/outline_m/{second}', expected=dict(minimum_m=MINIMUMS['edge_m']),
                   observed=f'{where}/outline_m/{first}')
    _check(sum(_side(points[0], a, b) for a, b in edges) > 0, 'OUTLINE', 'The points must run clockwise as seen from '
           'above, with x to the right and z down. Reverse them, or change the sign of z if the drawing has y up.',
           where + '/outline_m')
    return edges


def _holes(board, edges, where):
    holes = board['mounting_holes']
    _unique(holes, where + '/mounting_holes')
    for index, hole in enumerate(holes):
        place_of, radius = f'{where}/mounting_holes/{index}', hole['diameter_m'] / 2
        _check(hole['keepout_diameter_m'] >= hole['diameter_m'], 'HOLE', 'The kept space is smaller than the hole.',
               place_of + '/keepout_diameter_m', expected=dict(minimum_m=hole['diameter_m']))
        _check(_inside(hole['center_m'], edges) and min(_distance(hole['center_m'], *edge) for edge in edges)
               > radius, 'HOLE', 'The hole is not inside the outline.', place_of)
        for other in holes[:index]:
            _check(math.dist(hole['center_m'], other['center_m']) > radius + other['diameter_m'] / 2, 'HOLE',
                   'Two holes run into each other.', place_of)


def _on_board(center, size, box, where, size_where):
    """Check that a part belongs on a board of this size. A part may reach over the edge, as many do."""
    low, high = box
    _check(all(a <= part <= b for a, part, b in zip(low, center, high)), 'PLACE', 'The middle of this part is not over '
           'its board. Lengths are in meters.', where, expected=dict(minimum_m=list(low), maximum_m=list(high)))
    limit = 2 * max(b - a for a, b in zip(low, high))
    _check(max(size) <= limit, 'PLACE', 'This part is more than twice as long as its board. Lengths are in meters.',
           size_where, expected=dict(maximum_m=limit), observed=max(size))


def _heights(bottom, top, keepout, where):
    _check(bottom < top, 'HEIGHT', 'The upper end has to be above the lower end.', where)
    _check(keepout['bottom_m'] <= bottom + ROUNDING and keepout['top_m'] >= top - ROUNDING, 'HEIGHT', 'The kept space '
           'has to enclose the part itself.', where.rpartition('/')[0] + '/keepout',
           expected=dict(bottom_at_most_m=bottom, top_at_least_m=top))


def _plug(connector, where):
    """Check one connector alone."""
    _directions(connector, ('exit', 'pin_direction'), where)
    pins, size = connector['pins'], connector['housing_size_m']
    several = pins['rows'] > 1
    for name in ('row_pitch_m', 'second_row'):
        _check((pins[name] is not None) == several, 'PINS', 'Give this for two or more rows, and null for one row.',
               f'{where}/pins/{name}')
    _check(several or pins['numbering'] == 'along_rows', 'PINS', 'One row of pins is counted along_rows.',
           where + '/pins/numbering')
    rows = (pins['rows'] - 1) * (pins['row_pitch_m'] or 0)
    behind = pins['second_row'] in ('farther_from_exit', 'nearer_to_exit')
    # An offset housing still has to enclose the whole field.
    field = [length + 2 * abs(offset) for length, offset in zip(
        ((pins['columns'] - 1) * pins['pitch_m'], 0 if behind else rows, rows if behind else 0),
        (*connector['housing_offset_m'], 0))]
    for index, least in enumerate(field):
        _check(size[index] >= least - ROUNDING, 'HOUSING', 'The housing is smaller than its field of pins.',
               f'{where}/housing_size_m/{index}', expected=dict(minimum_m=least), observed=size[index])


def _assembly(value):
    names, boards, boxes = set(), {}, {}
    for name in ('boards', 'components', 'connectors', 'heatsinks'):
        _unique(value[name], '/' + name, names)
    for index, board in enumerate(value['boards']):
        where = f'/boards/{index}'
        _directions(board, ('up', 'forward'), where)
        _holes(board, _outline(board, where), where)
        boards[board['id']] = board
        boxes[board['id']] = [[pick(axis) for axis in zip(*board['outline_m'])] for pick in (min, max)]
    air = value['environment']
    if air is not None:
        _check((air['air_speed_m_s'] is not None) == (air['airflow'] == 'forced'), 'AIRFLOW', 'Give an air speed for '
               'forced airflow, and null for natural airflow.', '/environment/air_speed_m_s')
    components = {}
    for index, item in enumerate(value['components']):
        where, body, heat = f'/components/{index}', item['body'], item['thermal']
        _known(item['board'], boards, where + '/board')
        _on_board(item['center_m'], body['size_m'], boxes[item['board']], where + '/center_m', where + '/body/size_m')
        _check(body['shape'] == 'box' or body['size_m'][0] == body['size_m'][1], 'BODY', 'A cylinder needs two equal '
               'diameters.', where + '/body/size_m')
        _heights(body['bottom_m'], body['top_m'], item['keepout'], where + '/body')
        if heat is not None:
            _check(air is not None, 'ENVIRONMENT', 'A part with thermal data needs an environment.', '/environment')
            _check(heat['max_junction_c'] > air['ambient_c'], 'ENVIRONMENT', 'The air is already as hot as this part '
                   'may become.', where + '/thermal/max_junction_c', expected=dict(more_than=air['ambient_c']))
        components[item['id']] = item
    for index, item in enumerate(value['connectors']):
        where = f'/connectors/{index}'
        _known(item['board'], boards, where + '/board')
        _plug(item, where)
        low, high = boxes[item['board']]
        limits = list(zip((low[0], -boards[item['board']]['thickness_m'], low[1]), (high[0], 0, high[1])))
        _check(all(min(part) <= b + REACH_M and max(part) >= a - REACH_M for part, (a, b) in
                   zip(zip(*box_corners(housing_box(item))), limits)), 'PLACE', 'The housing does not reach its board. '
               'Check origin_m, the direction of exit and that lengths are in meters.', where + '/origin_m')
    cooled = set()
    for index, item in enumerate(value['heatsinks']):
        where = f'/heatsinks/{index}'
        for number, entry in enumerate(item['cools']):
            place_of = f'{where}/cools/{number}/component'
            _known(entry['component'], components, place_of)
            _check(entry['component'] not in cooled, 'DUPLICATE', 'This part is already cooled.', place_of)
            cooled.add(entry['component'])
            part, first = components[entry['component']], components[item['cools'][0]['component']]
            _check((part['board'], part['side']) == (first['board'], first['side']), 'HEATSINK', 'One heatsink cools '
                   'parts on one side of one board.', place_of)
            gap, angle = item['base_bottom_m'] - part['body']['top_m'], math.radians(item['turn_deg'])
            _check(-ROUNDING <= gap <= LIMITS['interface_gap_m'] + ROUNDING, 'HEATSINK', 'The base does not lie on '
                   'this part.', place_of, expected=dict(base_bottom_m=part['body']['top_m'],
                                                         largest_gap_m=LIMITS['interface_gap_m']),
                   observed=item['base_bottom_m'])
            x, z = (a - b for a, b in zip(part['center_m'], item['center_m']))
            own = x * math.cos(angle) - z * math.sin(angle), x * math.sin(angle) + z * math.cos(angle)
            _check(all(abs(part) <= size / 2 + ROUNDING for part, size in zip(own, item['base_size_m'])), 'HEATSINK',
                   'The base does not cover the middle of this part.', place_of)
        _on_board(item['center_m'], item['base_size_m'], boxes[first['board']], where + '/center_m',
                  where + '/base_size_m')
        _heights(item['base_bottom_m'], item['base_bottom_m'] + item['base_thickness_m'] + item['fins']['height_m'],
                 item['keepout'], where + '/fins')
        gap = fin_gap_m(item)
        _check(gap >= MINIMUMS['fin_gap_m'] - ROUNDING, 'FINS', 'This leaves no room between the fins.',
               where + '/fins', expected=dict(minimum_gap_m=MINIMUMS['fin_gap_m']), observed=gap)


def _pin(connector, run, side, where):
    """Check the pins of one end of a run."""
    count = connector['pins']['columns'] * connector['pins']['rows']
    for index, wire in enumerate(run['wires']):
        _check(wire[side + '_pin'] <= count, 'PINS', 'The connector has fewer pins.',
               f'{where}/wires/{index}/{side}_pin', expected=dict(maximum=count), observed=wire[side + '_pin'])
    if run['section']['shape'] == 'ribbon':
        first, last = (pin_place(connector, run['wires'][index][side + '_pin'])[1] for index in (0, -1))
        _check(first != last, 'RIBBON', 'The first and the last wire of a ribbon need pins in different columns, '
               'because they show which way the ribbon lies.', f'{where}/wires')


def _run(run, types, guides, where):
    """Check the section, the bend radius and the guides of one run."""
    section, wires = run['section'], [types[wire['wire_type']] for wire in run['wires']]
    width, thickness, outer = section['width_m'], section['thickness_m'], [wire['outer_diameter_m'] for wire in wires]
    if section['shape'] == 'bundle':
        _check(width == thickness, 'SECTION', 'A bundle is round, so both sizes are its diameter.', where + '/section')
        # No arrangement is smaller: two wires lie side by side, and the area holds them all.
        least = max(sum(sorted(outer)[-2:]), math.hypot(*outer))
        _check(thickness >= least - ROUNDING, 'SECTION', 'The wires do not fit into this diameter.', where + '/section',
               expected=dict(minimum_m=least, estimate_m=bundle_diameter_m(outer)), observed=thickness)
    else:
        _check(len(wires) > 1 and len({wire['id'] for wire in wires}) == 1, 'RIBBON', 'A ribbon has two or more wires '
               'of one type.', where + '/wires')
        least = len(wires) * conductor_diameter_m(wires[0]['awg'])
        _check(width >= least - ROUNDING and width > thickness, 'SECTION', 'The ribbon is too narrow for its wires.',
               where + '/section/width_m', expected=dict(minimum_m=max(least, thickness)), observed=width)
        _check(thickness >= outer[0] - ROUNDING, 'SECTION', 'The ribbon is thinner than its wires.',
               where + '/section/thickness_m', expected=dict(minimum_m=outer[0]), observed=thickness)
    least = max(RUN_BEND * thickness, *(wire['min_bend_radius_m'] for wire in wires))
    _check(run['min_bend_radius_m'] >= least - ROUNDING, 'BEND', 'A run cannot bend more tightly than its wires, or '
           f'than {RUN_BEND} times its thickness.', where + '/min_bend_radius_m', expected=dict(minimum_m=least),
           observed=run['min_bend_radius_m'])
    seen = set()
    for index, item in enumerate(run['passes']):
        place_of, ribbon = f'{where}/passes/{index}', section['shape'] == 'ribbon'
        _known(item['guide'], guides, place_of + '/guide')
        _check(item['guide'] not in seen, 'DUPLICATE', 'A run passes a guide only once.', place_of + '/guide')
        seen.add(item['guide'])
        guide = guides[item['guide']]
        _check((item['first_wire_side'] is not None) == ribbon, 'RIBBON', 'Say for a ribbon where its first wire is, '
               'and null for a bundle.', place_of + '/first_wire_side')
        _check(not ribbon or guide['across'] is not None, 'RIBBON', 'This guide has no across direction, so nothing '
               'says how the ribbon lies in it.', place_of + '/guide')
        room = guide['opening']['size_m']
        fits = (math.hypot(width, thickness) <= room[0] + ROUNDING if ribbon and guide['opening']['shape'] == 'round'
                else width <= room[0] + ROUNDING and thickness <= room[1] + ROUNDING)
        _check(fits, 'OPENING', 'The run does not fit through this guide.', place_of + '/guide',
               expected=dict(opening_m=room), observed=[width, thickness])


def _harness(value):
    for name in ('assemblies', 'connectors', 'keepouts', 'guides', 'wire_types', 'runs'):
        _unique(value[name], '/' + name)
    for index, item in enumerate(value['assemblies']):
        _directions(item, ('up', 'forward'), f'/assemblies/{index}')
    for index, item in enumerate(value['connectors']):
        _plug(item, f'/connectors/{index}')
    for index, item in enumerate(value['keepouts']):
        _check(all(low < high for low, high in zip(item['minimum_m'], item['maximum_m'])), 'KEEPOUT', 'Each part of '
               'maximum_m has to be greater than that of minimum_m.', f'/keepouts/{index}')
    guides, types = ({item['id']: item for item in value[name]} for name in ('guides', 'wire_types'))
    for index, item in enumerate(value['guides']):
        where, room = f'/guides/{index}', item['opening']
        _directions(item, ('axis',) if item['across'] is None else ('axis', 'across'), where)
        _check(room['shape'] == 'slot' or room['size_m'][0] == room['size_m'][1], 'OPENING', 'A round opening needs '
               'two equal diameters.', where + '/opening/size_m')
        _check(room['shape'] == 'round' or item['across'] is not None, 'OPENING', 'A slot needs an across direction.',
               where + '/across')
    for index, item in enumerate(value['wire_types']):
        where, outer, solid = f'/wire_types/{index}/', item['outer_diameter_m'], conductor_diameter_m(item['awg'])
        _check(outer > solid, 'WIRE', 'The outer diameter is not greater than the bare conductor of this gauge.',
               where + 'outer_diameter_m', expected=dict(more_than_m=solid), observed=outer)
        low, high = WIRE_BEND * outer, LARGEST_WIRE_BEND * outer
        _check(low - ROUNDING <= item['min_bend_radius_m'] <= high + ROUNDING, 'BEND', f'The bend radius of a wire is '
               f'{WIRE_BEND} to {LARGEST_WIRE_BEND} times its outer diameter.', where + 'min_bend_radius_m',
               expected=dict(minimum_m=low, maximum_m=high), observed=item['min_bend_radius_m'])
    total = sum(len(run['wires']) for run in value['runs'])
    _check(total <= LIMITS['wires'], 'LIMIT', 'The runs have too many wires together.', '/runs',
           expected=LIMITS['wires'], observed=total)
    assemblies, own = {item['id'] for item in value['assemblies']}, {item['id']: item for item in value['connectors']}
    wires, pins, through = set(), set(), {}
    for index, run in enumerate(value['runs']):
        where = f'/runs/{index}'
        _unique(run['wires'], where + '/wires', wires)
        for number, wire in enumerate(run['wires']):
            _known(wire['wire_type'], types, f'{where}/wires/{number}/wire_type')
        for side in ('start', 'end'):
            end = run[side]
            if end['assembly'] is None:
                _known(end['connector'], own, f'{where}/{side}/connector')
            else:
                _known(end['assembly'], assemblies, f'{where}/{side}/assembly')
        _check(run['start'] != run['end'], 'RUN', 'A run joins two different connectors.', where + '/end')
        for side in ('start', 'end'):
            for number, wire in enumerate(run['wires']):
                key = run[side]['assembly'], run[side]['connector'], wire[side + '_pin']
                _check(key not in pins, 'PIN_TAKEN', 'Another wire already uses this pin.',
                       f'{where}/wires/{number}/{side}_pin')
                pins.add(key)
            if run[side]['assembly'] is None:
                _pin(own[run[side]['connector']], run, side, where)
        _run(run, types, guides, where)
        for item in run['passes']:
            through.setdefault(item['guide'], []).extend(types[wire['wire_type']]['outer_diameter_m']
                                                         for wire in run['wires'])
    for index, guide in enumerate(value['guides']):
        round_one, room = guide['opening']['shape'] == 'round', guide['opening']['size_m']
        area = room[0] * room[1] * (math.pi / 4 if round_one else 1)
        needed = sum(outer * outer for outer in through.get(guide['id'], ())) * math.pi / 4
        _check(needed <= area * (1 + ROUNDING), 'OPENING', 'All runs together do not fit through this guide.',
               f'/guides/{index}/opening', expected=dict(maximum_m2=area), observed=needed)


def check_harness(harness, assemblies):
    """Check a valid harness against its valid assembly records, given by their IDs in the harness."""
    for index, run in enumerate(harness['runs']):
        for side in ('start', 'end'):
            end, where = run[side], f'/runs/{index}'
            if end['assembly'] is None:
                continue
            found = {item['id']: item for item in assemblies[end['assembly']]['connectors']}
            _check(end['connector'] in found, 'REFERENCE', 'The assembly has no connector with this name.',
                   f'{where}/{side}/connector')
            _pin(found[end['connector']], run, side, where)


_SEMANTICS = {ASSEMBLY: _assembly, HARNESS: _harness}


@lru_cache(maxsize=2)
def _validator(kind):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('HARNESS_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 4.0 an integer, but a consumer cannot count with it. Decimals do not mix with floats.
    strict = Draft202012Validator.TYPE_CHECKER.redefine_many(dict(
        integer=lambda checker, item: type(item) is int,
        number=lambda checker, item: isinstance(item, (int, float)) and not isinstance(item, bool)))
    return validators.extend(Draft202012Validator, type_checker=strict)(schemas()[kind + '.schema.json'])


def _schema_check(value, kind):
    validator = _validator(kind)
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('HARNESS_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from exc
    if error is None:
        return
    while error.validator == 'anyOf':  # nullable(): the value is not null, so the error is in the first branch.
        error = next(item for item in error.context if item.schema_path[0] == 0)
    # Library messages repeat the rejected value or field name, which may be a local path.
    # Every name used here comes from the schema.
    path, message = list(error.absolute_path), 'This value is not valid here.'
    expected = {error.validator: error.validator_value}
    if error.validator == 'required':
        message = 'This object lacks a required field.'
        expected = dict(required=[name for name in error.validator_value if name not in error.instance])
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', dict(properties=list(error.schema['properties']))
    elif error.validator == 'pattern':
        expected = None  # A long expression would not help.
    elif error.validator in ('minimum', 'maximum') and any(str(part).endswith('_m') for part in path[-3:]):
        message = 'This length is out of range. Lengths are in meters, so 1.6 mm is 0.0016.'
    raise RigError('HARNESS_SCHEMA', message, stage=STAGE, asset='/' + '/'.join(map(str, path)), expected=expected)


def add_files(files, value, place_of=''):
    """Add the files that a valid record declares to files and return those that are new, as (location, record).

    files maps each path in lower case to its record, so that several records can be compared.
    place_of is the location of this record in the one that names it.
    """
    new = []
    for where, item in file_references(value):
        where = place_of + where
        try:
            portable_path(item['path'])
            portable_name(item['path'])  # Also refuses names that are not valid UTF-8.
        except ValueError:
            raise RigError('HARNESS_PATH', 'Use a relative path that is portable to every system.', stage=STAGE,
                           asset=where) from None
        name = item['path'].casefold()
        if name not in files:
            files[name] = item
            new.append((where, item))
        _check(files[name] == item, 'PATH', 'Two records disagree about one file, or their paths differ only in case.',
               where)
    total = sum(item['bytes'] for item in files.values())
    _check(total <= LIMITS['total_bytes'], 'LIMIT', 'The declared files are too large together.', '/',
           expected=LIMITS['total_bytes'], observed=total)
    return new


def validate_contract(value):
    """Validate strict shape and internal consistency; never read a file. A harness also needs check_harness."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'HARNESS_KIND', 'Expected one of the two harness record kinds.', stage=STAGE,
            expected=list(KINDS))
    _schema_check(value, kind)
    _SEMANTICS[kind](value)
    add_files({}, value)
    return value
