"""Parametric FEFCO 0201 (regular slotted container) dieline generator.

Generates a validated flat packaging-dieline-spec record (in meters) and a
deterministic physical-size SVG with separate BLEED, CREASE, PERF and CUT
groups. Uses packaging_planar.validate_layout to verify that flat panels,
cuts and creases have zero overlaps, containments, duplicates or crossings.
"""

import argparse
import json
import math
from pathlib import Path
import sys
from xml.sax.saxutils import quoteattr

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from packaging_planar import validate_layout

SCHEMA_NAME = 'packaging-dieline-spec'
SCHEMA_VERSION = '1.0'
PRESET_FEFCO_0201 = 'fefco_0201'

UNIT_FACTORS = {
    'm': 1.0,
    'cm': 100.0,
    'mm': 1000.0,
    'in': 1000.0 / 25.4,
}

ASSUMPTIONS = (
    'Interior dimensions (length_m, width_m, height_m) and board caliper_m are in meters.',
    'Wall strip score-to-score widths add one caliper per panel: length_m + caliper_m and width_m + caliper_m.',
    'Wall body height between top and bottom flap scores is height_m + 2 * caliper_m.',
    'All eight flaps have length (width_m + caliper_m) / 2 so outer flaps meet at the centerline.',
    'fefco_0201 requires length_m >= width_m so opposing inner flaps have non-negative tip clearance (length_m - width_m).',
    'Each flap is inset by slot_width_m / 2 on both sides so every corner forms a full slot_width_m gap when glued.',
    'Default slot_width_m is 2 * caliper_m; default glue_tab_width_m is max(3 * caliper_m, min(0.035, 0.5 * width_m)).',
    'Default glue_tab_taper_m is min(2 * caliper_m, 0.25 * body_height_m); default bleed_m is 0.003 m.',
    'Standard fefco_0201 emits an empty PERF group and zero duplicate cut or crease strokes.',
    'Geometry is flat and un-folded; 3D fold kinematics remain separate in packaging_fold3d.',
)


def _real_number(value, name):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be a finite real number')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite real number') from exc
    if not math.isfinite(result):
        raise ValueError(f'{name} must be a finite real number')
    return result


def _positive_float(value, name):
    result = _real_number(value, name)
    if result <= 0.0:
        raise ValueError(f'{name} must be greater than zero')
    return result


def _non_negative_float(value, name):
    result = _real_number(value, name)
    if result < 0.0:
        raise ValueError(f'{name} must be non-negative')
    return result


def _round_m(value):
    # Clean IEEE noise while keeping sub-nanometer precision in meters.
    return round(float(value), 12)


def _pt(x, y):
    return (_round_m(x), _round_m(y))


def _seg(a, b):
    return (a, b)


def build_fefco_0201_spec(
    length_m,
    width_m,
    height_m,
    caliper_m,
    *,
    slot_width_m=None,
    glue_tab_width_m=None,
    glue_tab_taper_m=None,
    bleed_m=0.003,
):
    """Build and validate a FEFCO 0201 slotted box dieline specification."""
    length = _positive_float(length_m, 'length_m')
    width = _positive_float(width_m, 'width_m')
    height = _positive_float(height_m, 'height_m')
    caliper = _positive_float(caliper_m, 'caliper_m')
    bleed = _non_negative_float(bleed_m, 'bleed_m')

    if width > length:
        raise ValueError(
            'width_m must be less than or equal to length_m for fefco_0201 '
            'so opposing inner flaps leave non-negative clearance'
        )

    panel_l = length + caliper
    panel_w = width + caliper
    body_h = height + 2.0 * caliper
    flap_h = (width + caliper) / 2.0

    slot = 2.0 * caliper if slot_width_m is None else _positive_float(slot_width_m, 'slot_width_m')
    tab_w = (
        max(3.0 * caliper, min(0.035, 0.5 * width))
        if glue_tab_width_m is None
        else _positive_float(glue_tab_width_m, 'glue_tab_width_m')
    )
    tab_taper = (
        min(2.0 * caliper, 0.25 * body_h)
        if glue_tab_taper_m is None
        else _non_negative_float(glue_tab_taper_m, 'glue_tab_taper_m')
    )

    length_flap_w = panel_l - slot
    width_flap_w = panel_w - slot
    tab_inner_h = body_h - 2.0 * tab_taper

    if length_flap_w <= 0.0:
        raise ValueError(
            'length panel leaves no usable flap clearance after subtracting slot_width_m'
        )
    if width_flap_w <= 0.0:
        raise ValueError(
            'width panel leaves no usable flap clearance after subtracting slot_width_m'
        )
    if flap_h <= 0.0:
        raise ValueError('flap length must be greater than zero')
    if tab_inner_h <= 0.0:
        raise ValueError(
            'glue_tab_taper_m leaves no usable glue tab edge height'
        )

    half_slot = slot / 2.0

    x0 = 0.0
    x1 = tab_w
    x2 = x1 + panel_l
    x3 = x2 + panel_w
    x4 = x3 + panel_l
    x5 = x4 + panel_w

    y0 = 0.0
    y1 = flap_h
    y2 = flap_h + body_h
    y3 = y2 + flap_h

    wall_specs = (
        ('front', x1, x2),
        ('right', x2, x3),
        ('back', x3, x4),
        ('left', x4, x5),
    )

    # Consistent clockwise winding in y-down sheet coordinates.
    panels = {
        'glue_tab': (
            _pt(x0, y1 + tab_taper),
            _pt(x1, y1),
            _pt(x1, y2),
            _pt(x0, y2 - tab_taper),
        ),
    }
    panel_tree = {
        'glue_tab': {
            'vertices': panels['glue_tab'],
            'parent': 'front',
            'hinge': (_pt(x1, y1), _pt(x1, y2)),
        },
    }

    for index, (name, xa, xb) in enumerate(wall_specs):
        panels[name] = (
            _pt(xa, y1),
            _pt(xb, y1),
            _pt(xb, y2),
            _pt(xa, y2),
        )
        parent = None if index == 0 else wall_specs[index - 1][0]
        hinge = None if index == 0 else (_pt(xa, y1), _pt(xa, y2))
        panel_tree[name] = {
            'vertices': panels[name],
            'parent': parent,
            'hinge': hinge,
        }

        fxa = xa + half_slot
        fxb = xb - half_slot
        panels[f'{name}_top_flap'] = (
            _pt(fxa, y0),
            _pt(fxb, y0),
            _pt(fxb, y1),
            _pt(fxa, y1),
        )
        panel_tree[f'{name}_top_flap'] = {
            'vertices': panels[f'{name}_top_flap'],
            'parent': name,
            'hinge': (_pt(fxa, y1), _pt(fxb, y1)),
        }
        panels[f'{name}_bottom_flap'] = (
            _pt(fxa, y2),
            _pt(fxb, y2),
            _pt(fxb, y3),
            _pt(fxa, y3),
        )
        panel_tree[f'{name}_bottom_flap'] = {
            'vertices': panels[f'{name}_bottom_flap'],
            'parent': name,
            'hinge': (_pt(fxa, y2), _pt(fxb, y2)),
        }

    # 12 non-overlapping crease lines (4 vertical wall folds + 8 flap folds).
    creases = {
        'crease_tab_front': _seg(_pt(x1, y1), _pt(x1, y2)),
        'crease_front_right': _seg(_pt(x2, y1), _pt(x2, y2)),
        'crease_right_back': _seg(_pt(x3, y1), _pt(x3, y2)),
        'crease_back_left': _seg(_pt(x4, y1), _pt(x4, y2)),
    }
    for name, xa, xb in wall_specs:
        fxa = xa + half_slot
        fxb = xb - half_slot
        creases[f'crease_{name}_top'] = _seg(_pt(fxa, y1), _pt(fxb, y1))
        creases[f'crease_{name}_bottom'] = _seg(_pt(fxa, y2), _pt(fxb, y2))

    # Closed outer die-cut contour with zero duplicate or overlapping segments.
    cuts = {
        'cut_glue_tab_outer': _seg(_pt(x0, y2 - tab_taper), _pt(x0, y1 + tab_taper)),
        'cut_glue_tab_top': _seg(_pt(x0, y1 + tab_taper), _pt(x1, y1)),
        'cut_front_top_shoulder': _seg(_pt(x1, y1), _pt(x1 + half_slot, y1)),
        'cut_left_top_shoulder': _seg(_pt(x5 - half_slot, y1), _pt(x5, y1)),
        'cut_left_outer': _seg(_pt(x5, y1), _pt(x5, y2)),
        'cut_left_bottom_shoulder': _seg(_pt(x5, y2), _pt(x5 - half_slot, y2)),
        'cut_front_bottom_shoulder': _seg(_pt(x1 + half_slot, y2), _pt(x1, y2)),
        'cut_glue_tab_bottom': _seg(_pt(x1, y2), _pt(x0, y2 - tab_taper)),
    }

    for name, xa, xb in wall_specs:
        fxa = xa + half_slot
        fxb = xb - half_slot
        cuts[f'cut_{name}_top_left'] = _seg(_pt(fxa, y1), _pt(fxa, y0))
        cuts[f'cut_{name}_top_outer'] = _seg(_pt(fxa, y0), _pt(fxb, y0))
        cuts[f'cut_{name}_top_right'] = _seg(_pt(fxb, y0), _pt(fxb, y1))
        cuts[f'cut_{name}_bottom_right'] = _seg(_pt(fxb, y2), _pt(fxb, y3))
        cuts[f'cut_{name}_bottom_outer'] = _seg(_pt(fxb, y3), _pt(fxa, y3))
        cuts[f'cut_{name}_bottom_left'] = _seg(_pt(fxa, y3), _pt(fxa, y2))

    slot_joints = (
        ('front_right', x2),
        ('right_back', x3),
        ('back_left', x4),
    )
    for joint_name, xj in slot_joints:
        cuts[f'cut_top_slot_{joint_name}'] = _seg(_pt(xj - half_slot, y1), _pt(xj + half_slot, y1))
        cuts[f'cut_bottom_slot_{joint_name}'] = _seg(_pt(xj + half_slot, y2), _pt(xj - half_slot, y2))

    diagnostics = validate_layout(panels, cuts, creases)
    if diagnostics:
        raise ValueError(f'planar validation failed: {diagnostics}')

    total_w = _round_m(x5)
    total_h = _round_m(y3)
    bleed_bounds = {
        'min_x': _round_m(-bleed),
        'min_y': _round_m(-bleed),
        'max_x': _round_m(total_w + bleed),
        'max_y': _round_m(total_h + bleed),
        'width': _round_m(total_w + 2.0 * bleed),
        'height': _round_m(total_h + 2.0 * bleed),
    }

    bleed_segments = {}
    if bleed > 0.0:
        bx0, by0 = bleed_bounds['min_x'], bleed_bounds['min_y']
        bx1, by1 = bleed_bounds['max_x'], bleed_bounds['max_y']
        bleed_segments['bleed_rect'] = (_pt(bx0, by0), _pt(bx1, by1))

    return {
        'schema': SCHEMA_NAME,
        'version': SCHEMA_VERSION,
        'preset': PRESET_FEFCO_0201,
        'unit': 'm',
        'dimensions_m': {
            'length_m': _round_m(length),
            'width_m': _round_m(width),
            'height_m': _round_m(height),
            'caliper_m': _round_m(caliper),
        },
        'allowances_m': {
            'slot_width_m': _round_m(slot),
            'glue_tab_width_m': _round_m(tab_w),
            'glue_tab_taper_m': _round_m(tab_taper),
            'bleed_m': _round_m(bleed),
            'length_panel_allowance_m': _round_m(caliper),
            'width_panel_allowance_m': _round_m(caliper),
            'height_allowance_m': _round_m(2.0 * caliper),
            'flap_length_allowance_m': _round_m(caliper / 2.0),
            'inner_flap_tip_clearance_m': _round_m(length - width),
        },
        'panel_sizes_m': {
            'length_panel_width_m': _round_m(panel_l),
            'width_panel_width_m': _round_m(panel_w),
            'body_height_m': _round_m(body_h),
            'flap_length_m': _round_m(flap_h),
            'slot_width_m': _round_m(slot),
            'length_flap_width_m': _round_m(length_flap_w),
            'width_flap_width_m': _round_m(width_flap_w),
            'glue_tab_width_m': _round_m(tab_w),
            'glue_tab_inner_height_m': _round_m(tab_inner_h),
        },
        'bounds_m': {
            'min_x': 0.0,
            'min_y': 0.0,
            'max_x': total_w,
            'max_y': total_h,
            'width': total_w,
            'height': total_h,
        },
        'bleed_bounds_m': bleed_bounds,
        'panels': panels,
        'panel_tree': panel_tree,
        'segments': {
            'cut': cuts,
            'crease': creases,
            'perf': {},
            'bleed': bleed_segments,
        },
        'validation': {
            'validator': 'packaging_planar.validate_layout',
            'diagnostics': diagnostics,
            'ok': True,
        },
        'assumptions': list(ASSUMPTIONS),
    }


def _fmt(value, precision=4):
    return f'{value:.{precision}f}'


def render_svg(spec, *, unit='mm'):
    """Render a deterministic physical-size SVG with BLEED, CREASE, PERF and CUT groups."""
    if unit not in UNIT_FACTORS:
        raise ValueError(f'unsupported SVG unit {unit!r}; expected one of {sorted(UNIT_FACTORS)}')

    scale = UNIT_FACTORS[unit]
    bleed_bounds = spec['bleed_bounds_m']
    offset_x = -bleed_bounds['min_x']
    offset_y = -bleed_bounds['min_y']
    svg_w = bleed_bounds['width'] * scale
    svg_h = bleed_bounds['height'] * scale

    stroke_w = 0.00025 * scale
    crease_dash = f'{_fmt(0.003 * scale)} {_fmt(0.002 * scale)}'
    perf_dash = f'{_fmt(0.0015 * scale)} {_fmt(0.0015 * scale)}'

    def tx(x):
        return _fmt((x + offset_x) * scale)

    def ty(y):
        return _fmt((y + offset_y) * scale)

    def line_elements(segment_map):
        lines = []
        for seg_id in sorted(segment_map):
            (x1, y1), (x2, y2) = segment_map[seg_id]
            lines.append(
                f'    <line id={quoteattr(seg_id)} x1="{tx(x1)}" y1="{ty(y1)}" '
                f'x2="{tx(x2)}" y2="{ty(y2)}"/>'
            )
        return lines

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{_fmt(svg_w)}{unit}" height="{_fmt(svg_h)}{unit}" '
            f'viewBox="0 0 {_fmt(svg_w)} {_fmt(svg_h)}" '
            f'data-schema={quoteattr(spec["schema"])} '
            f'data-preset={quoteattr(spec["preset"])} '
            f'data-unit={quoteattr(unit)}>'
        ),
        (
            f'  <g id="BLEED" fill="none" stroke="#00a8e8" '
            f'stroke-width="{_fmt(stroke_w)}" data-layer="BLEED">'
        ),
    ]

    if 'bleed_rect' in spec['segments']['bleed']:
        (bx0, by0), (bx1, by1) = spec['segments']['bleed']['bleed_rect']
        bw = (bx1 - bx0) * scale
        bh = (by1 - by0) * scale
        parts.append(
            f'    <rect id="bleed_rect" x="{tx(bx0)}" y="{ty(by0)}" '
            f'width="{_fmt(bw)}" height="{_fmt(bh)}"/>'
        )
    parts.append('  </g>')

    parts.append(
        f'  <g id="CREASE" fill="none" stroke="#0057b8" '
        f'stroke-width="{_fmt(stroke_w)}" stroke-dasharray="{crease_dash}" '
        f'data-layer="CREASE">'
    )
    parts.extend(line_elements(spec['segments']['crease']))
    parts.append('  </g>')

    parts.append(
        f'  <g id="PERF" fill="none" stroke="#008a00" '
        f'stroke-width="{_fmt(stroke_w)}" stroke-dasharray="{perf_dash}" '
        f'data-layer="PERF">'
    )
    parts.extend(line_elements(spec['segments']['perf']))
    parts.append('  </g>')

    parts.append(
        f'  <g id="CUT" fill="none" stroke="#d40000" '
        f'stroke-width="{_fmt(stroke_w)}" data-layer="CUT">'
    )
    parts.extend(line_elements(spec['segments']['cut']))
    parts.append('  </g>')

    parts.append('</svg>')
    return '\n'.join(parts) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Generate a validated FEFCO 0201 slotted carton dieline SVG and spec JSON.',
    )
    parser.add_argument('--length-m', type=float, required=True, help='Interior length in meters.')
    parser.add_argument('--width-m', type=float, required=True, help='Interior width in meters.')
    parser.add_argument('--height-m', type=float, required=True, help='Interior height in meters.')
    parser.add_argument('--caliper-m', type=float, required=True, help='Board caliper in meters.')
    parser.add_argument('--slot-width-m', type=float, default=None, help='Optional slot width in meters.')
    parser.add_argument('--glue-tab-width-m', type=float, default=None, help='Optional glue tab width in meters.')
    parser.add_argument('--glue-tab-taper-m', type=float, default=None, help='Optional glue tab taper in meters.')
    parser.add_argument('--bleed-m', type=float, default=0.003, help='Outer bleed margin in meters.')
    parser.add_argument('--unit', choices=sorted(UNIT_FACTORS), default='mm', help='Physical SVG unit.')
    parser.add_argument('--svg', type=Path, help='Output SVG path.')
    parser.add_argument('--spec', type=Path, help='Output spec JSON path.')
    args = parser.parse_args(argv)

    spec = build_fefco_0201_spec(
        length_m=args.length_m,
        width_m=args.width_m,
        height_m=args.height_m,
        caliper_m=args.caliper_m,
        slot_width_m=args.slot_width_m,
        glue_tab_width_m=args.glue_tab_width_m,
        glue_tab_taper_m=args.glue_tab_taper_m,
        bleed_m=args.bleed_m,
    )
    svg = render_svg(spec, unit=args.unit)

    if args.spec is not None:
        args.spec.parent.mkdir(parents=True, exist_ok=True)
        args.spec.write_text(json.dumps(spec, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    if args.svg is not None:
        args.svg.parent.mkdir(parents=True, exist_ok=True)
        args.svg.write_text(svg, encoding='utf-8')
    if args.svg is None and args.spec is None:
        sys.stdout.write(svg)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
