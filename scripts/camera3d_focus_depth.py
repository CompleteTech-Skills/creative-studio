"""Thin-lens depth-of-field preview for validated Camera3D optics.

The result is a geometric estimate from the thin-lens model, not render evidence.
"""
from __future__ import annotations

import math


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'camera3d focus preview {name} must be finite and positive')
    return float(value)


def preview(optics, render, depths_m, acceptable_blur_px):
    """Return acceptable focus distances and predicted blur for axial depths.

    Distances are measured from the entrance pupil in meters. Sensor-plane blur
    is converted to pixels using the effective horizontal optical gate.
    """
    from camera3d_contracts import validate
    from camera3d_math import optical_gate

    validate(optics, 'optics')
    validate(render, 'render')
    projection = optics['projection']
    dof = optics['depth_of_field']
    if projection['type'] != 'perspective':
        raise ValueError('camera3d focus preview supports perspective optics only')
    if not dof['enabled']:
        raise ValueError('camera3d focus preview requires depth of field to be enabled')
    if not math.isclose(float(dof['anamorphic_ratio']), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError('camera3d focus preview does not support anamorphic settings')

    f = _positive(projection['focal_length_mm'], 'focal length') / 1000.0
    focus = _positive(dof['focus_distance_m'], 'focus distance')
    if focus <= f:
        raise ValueError('camera3d focus distance must exceed focal length')
    aperture = _positive(dof['f_stop'], 'f-stop')
    blur_limit = _positive(acceptable_blur_px, 'acceptable blur diameter')
    width_mm, _ = optical_gate(optics, render)
    pixel_pitch_m = width_mm / 1000.0 / render['width']
    c = blur_limit * pixel_pitch_m

    # The thin-lens boundary equations use f²/(N*c); the conventional
    # hyperfocal distance adds f to that term.
    hyperfocal_term = f * f / (aperture * c)
    hyperfocal = hyperfocal_term + f
    near = hyperfocal_term * focus / (hyperfocal_term + focus - f)
    far_denominator = hyperfocal_term - (focus - f)
    far = None if far_denominator <= 0 else hyperfocal_term * focus / far_denominator

    predicted = []
    for depth in depths_m:
        distance = _positive(depth, 'axial depth')
        if distance <= f:
            raise ValueError('camera3d axial depth must exceed focal length')
        # Blur circle at the focused image plane, from the thin-lens equation.
        circle_m = f * f * abs(distance - focus) / (aperture * distance * (focus - f))
        predicted.append({'depth_m': distance, 'blur_px': circle_m / pixel_pitch_m})

    return {
        'assumptions': 'Thin lens; distances measured from the entrance pupil; on-axis point subjects; geometric circle of confusion; horizontal effective gate maps to pixel diameter; no diffraction, motion, or render effects. This is an estimate, not render evidence.',
        'near_m': near,
        'far_m': far,
        'hyperfocal_m': hyperfocal,
        'acceptable_blur_px': blur_limit,
        'predicted_blur_px': predicted,
    }
