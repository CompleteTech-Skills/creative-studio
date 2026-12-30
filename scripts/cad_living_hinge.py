"""Create a two-dimensional kerf-slot living-hinge pattern.

All dimensions and exported coordinates are millimeters. The radius estimate
uses the outer-fiber strain model ``epsilon = t / (2 R + t)``. It assumes a
constant-thickness sheet bent to a circular neutral surface and takes the
outer-fiber distance as half the thickness. Solving for radius gives
``R = t * (1 / epsilon_allowable - 1) / 2``. Material strain is caller-supplied.
The estimate ignores slot-end stress concentration, anisotropy, temperature,
fatigue, creep, bend direction, and manufacturing effects; it does not predict
service life or certify a material or design.
"""

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET

MAX_PATHS = 10000


@dataclass(frozen=True)
class LivingHingeSpec:
    sheet_width_mm: float
    sheet_height_mm: float
    thickness_mm: float
    slot_length_mm: float
    slot_width_mm: float
    pitch_x_mm: float
    pitch_y_mm: float
    web_mm: float
    edge_allowance_mm: float
    material: str
    allowable_strain: float


@dataclass(frozen=True)
class LivingHingePattern:
    width_mm: float
    height_mm: float
    thickness_mm: float
    slots: tuple
    material: str
    allowable_strain: float
    minimum_bend_radius_mm: float


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f'{name} must be a finite number')
    return float(value)


def minimum_bend_radius(thickness_mm, allowable_strain):
    """Calculate radius from ``epsilon = t / (2R + t)`` and a strain limit.

    The caller supplies material allowable strain as a dimensionless value in
    (0, 1]. The model assumes uniform circular bending and outer-fiber strain
    ``t / (2R + t)``. A value of one gives its zero-radius limiting case. This
    ignores kerf-end stress concentration, fatigue, creep, anisotropy and
    manufacturing effects; it is not a service-life or certification result.
    """
    t = _number(thickness_mm, 'thickness')
    strain = _number(allowable_strain, 'allowable strain')
    if t <= 0 or not 0 < strain <= 1:
        raise ValueError('thickness must be positive and allowable strain must be in (0, 1]')
    return max(0.0, t * (1.0 / strain - 1.0) / 2.0)


def living_hinge_pattern(spec: LivingHingeSpec) -> LivingHingePattern:
    """Build staggered rectangular slots fully contained in the sheet.

    Pitches are center-to-center. Alternate rows shift by half an x pitch.
    Web is the minimum nominal separation between slot edges; edge allowance
    measures from a panel edge to the nearest slot edge.
    """
    names = ('sheet_width_mm', 'sheet_height_mm', 'thickness_mm', 'slot_length_mm',
             'slot_width_mm', 'pitch_x_mm', 'pitch_y_mm', 'web_mm',
             'edge_allowance_mm', 'allowable_strain')
    vals = {name: _number(getattr(spec, name), name.replace('_mm', '').replace('_', ' '))
            for name in names}
    if not isinstance(spec.material, str) or not spec.material.strip():
        raise ValueError('material must be a non-empty name')
    w, h, t = vals['sheet_width_mm'], vals['sheet_height_mm'], vals['thickness_mm']
    length, sw = vals['slot_length_mm'], vals['slot_width_mm']
    px, py, web, edge = (vals[k] for k in ('pitch_x_mm', 'pitch_y_mm', 'web_mm', 'edge_allowance_mm'))
    strain = vals['allowable_strain']
    if min(w, h, t, length, sw, px, py) <= 0 or min(web, edge) < 0:
        raise ValueError('panel, thickness, slots and pitches must be positive; allowances non-negative')
    if not 0 < strain <= 1:
        raise ValueError('allowable strain must be in (0, 1]')
    if length + web > px or sw + web > py:
        raise ValueError('slot pitches collapse the required web')
    if length + 2 * edge > w or sw + 2 * edge > h:
        raise ValueError('slot and edge allowance do not fit within the sheet')

    slots = []
    y = edge + sw / 2
    row = 0
    while y + sw / 2 <= h - edge + 1e-12:
        x = edge + length / 2 + (px / 2 if row % 2 else 0.0)
        while x + length / 2 <= w - edge + 1e-12:
            slots.append(((x-length/2, y-sw/2), (x+length/2, y-sw/2),
                          (x+length/2, y+sw/2), (x-length/2, y+sw/2)))
            if len(slots) > MAX_PATHS:
                raise ValueError(f'pattern exceeds maximum path count ({MAX_PATHS})')
            x += px
        y += py
        row += 1
    if not slots:
        raise ValueError('sheet contains no complete slots')
    return LivingHingePattern(w, h, t, tuple(slots), spec.material.strip(), strain,
                              minimum_bend_radius(t, strain))


def to_svg(pattern: LivingHingePattern) -> str:
    """Serialize slot outlines to deterministic SVG with millimeter units."""
    def fmt(value):
        return format(value, '.17g')
    root = ET.Element('svg', {'xmlns': 'http://www.w3.org/2000/svg',
                              'width': fmt(pattern.width_mm) + 'mm',
                              'height': fmt(pattern.height_mm) + 'mm',
                              'viewBox': f'0 0 {fmt(pattern.width_mm)} {fmt(pattern.height_mm)}'})
    group = ET.SubElement(root, 'g', {'id': 'slots', 'fill': 'none', 'stroke': 'black'})
    for slot in pattern.slots:
        ET.SubElement(group, 'polygon', {'points': ' '.join(f'{fmt(x)},{fmt(y)}' for x, y in slot)})
    return ET.tostring(root, encoding='unicode', short_empty_elements=True)


def to_dxf(pattern: LivingHingePattern) -> str:
    """Serialize the same closed slot paths as ASCII DXF in millimeters."""
    pairs = [(0, 'SECTION'), (2, 'HEADER'), (9, '$ACADVER'), (1, 'AC1015'),
             (9, '$INSUNITS'), (70, '4'), (0, 'ENDSEC'), (0, 'SECTION'), (2, 'ENTITIES')]
    for slot in pattern.slots:
        pairs.extend([(0, 'LWPOLYLINE'), (100, 'AcDbEntity'), (8, 'SLOTS'),
                      (100, 'AcDbPolyline'), (90, '4'), (70, '1')])
        for x, y in slot:
            pairs.extend([(10, format(x, '.17g')), (20, format(y, '.17g'))])
    pairs.extend([(0, 'ENDSEC'), (0, 'EOF')])
    return ''.join(f'{code}\n{value}\n' for code, value in pairs)
