"""Develop a constant-width strip from outside flange dimensions, in millimeters.

Each flange except the last specifies the included *turn* angle (strictly between
0 and 180 degrees) and direction of the bend following it. The last flange has
no following bend. Outside lengths run between the theoretical intersections of
adjacent outside faces, or from such an intersection to a free end. Directions
mark the flat pattern and do not change its developed length. This model does
not account for tooling, springback, reliefs, cutouts or collisions.
"""

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class Flange:
    length_mm: float
    bend_angle_deg: float = 0
    direction: str = ''


@dataclass(frozen=True)
class SheetMetalSpec:
    thickness_mm: float
    bend_radius_mm: float
    width_mm: float
    flanges: tuple[Flange, ...]
    k_factor: float = 0.4


@dataclass(frozen=True)
class Bend:
    x_mm: float
    angle_deg: float
    direction: str
    setback_mm: float
    allowance_mm: float
    deduction_mm: float


@dataclass(frozen=True)
class FlatPattern:
    length_mm: float
    width_mm: float
    outline: tuple[tuple[float, float], ...]
    bends: tuple[Bend, ...]


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f'{name} must be a finite number')
    return value


def unfold(spec: SheetMetalSpec) -> FlatPattern:
    """Return the cut rectangle and bend centerlines, with per-bend values.

    A flange must have positive straight material after both adjacent setbacks,
    beyond a relative tolerance of 1e-12 for floating-point rounding.
    A zero inside radius is allowed; K is the neutral-axis fraction of thickness.
    """
    thickness = _number(spec.thickness_mm, 'thickness')
    radius = _number(spec.bend_radius_mm, 'radius')
    width = _number(spec.width_mm, 'width')
    k = _number(spec.k_factor, 'K factor')
    if thickness <= 0 or radius < 0 or width <= 0 or not 0 <= k <= 1:
        raise ValueError('invalid thickness, radius, width or K factor')
    if not spec.flanges:
        raise ValueError('at least one flange is required')

    lengths = []
    joints = []
    for index, flange in enumerate(spec.flanges):
        length = _number(flange.length_mm, 'flange length')
        angle = _number(flange.bend_angle_deg, 'bend angle')
        if length <= 0:
            raise ValueError('flange length must be positive')
        lengths.append(length)
        if index == len(spec.flanges) - 1:
            if angle != 0 or flange.direction != '':
                raise ValueError('last flange cannot have a following bend')
            continue
        if not 0 < angle < 180 or flange.direction not in ('up', 'down'):
            raise ValueError('bend requires an angle between 0 and 180 and direction up or down')
        radians = math.radians(angle)
        setback = (radius + thickness) * math.tan(radians / 2)
        allowance = radians * (radius + k * thickness)
        deduction = 2 * setback - allowance
        for name, value in (('setback', setback), ('allowance', allowance),
                            ('deduction', deduction)):
            _number(value, name)
        joints.append((angle, flange.direction, setback, allowance, deduction))

    position = 0.0
    bends = []
    for index, length in enumerate(lengths):
        previous = joints[index - 1][2] if index else 0
        following = joints[index][2] if index < len(joints) else 0
        setbacks = previous + following
        straight = length - setbacks
        if (not math.isfinite(straight) or straight <= 0 or
                (setbacks > 0 and math.isclose(length, setbacks, rel_tol=1e-12))):
            raise ValueError('flange is too short for adjacent bend setbacks')
        position += straight
        if index < len(joints):
            angle, direction, setback, allowance, deduction = joints[index]
            bends.append(Bend(position + allowance / 2, angle, direction,
                              setback, allowance, deduction))
            position += allowance
        _number(position, 'developed length')
    # A positive straight can round away at the accumulated length.
    previous_x = 0.0
    for bend in bends:
        if not previous_x < bend.x_mm < position:
            raise ValueError('bend positions must increase strictly inside the strip')
        previous_x = bend.x_mm
    outline = ((0, 0), (position, 0), (position, width), (0, width))
    return FlatPattern(position, width, outline, tuple(bends))


def to_svg(pattern: FlatPattern) -> str:
    """Serialize the pattern as an SVG with millimeter dimensions and layers."""
    # Use the built-in representations to preserve precision without subclass
    # wrappers such as np.float64(...), which are invalid SVG numbers.
    def fmt(value):
        return int.__repr__(value) if isinstance(value, int) else float.__repr__(value)

    svg = ET.Element('svg', {'xmlns': 'http://www.w3.org/2000/svg',
                            'width': fmt(pattern.length_mm) + 'mm',
                            'height': fmt(pattern.width_mm) + 'mm',
                            'viewBox': f'0 0 {fmt(pattern.length_mm)} {fmt(pattern.width_mm)}'})
    cut = ET.SubElement(svg, 'g', {'id': 'cut', 'fill': 'none', 'stroke': 'black'})
    ET.SubElement(cut, 'polygon', {'points': ' '.join(f'{fmt(x)},{fmt(y)}' for x, y in pattern.outline)})
    bend = ET.SubElement(svg, 'g', {'id': 'bend', 'fill': 'none', 'stroke': 'blue'})
    for line in pattern.bends:
        ET.SubElement(bend, 'line', {'x1': fmt(line.x_mm), 'y1': '0',
                                     'x2': fmt(line.x_mm), 'y2': fmt(pattern.width_mm),
                                     'data-direction': line.direction,
                                     'data-angle-deg': fmt(line.angle_deg)})
    return ET.tostring(svg, encoding='unicode')
