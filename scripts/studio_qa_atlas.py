"""Evaluate supported Studio QA rubric rules against a supplied sprite atlas."""
from __future__ import annotations

import os
import stat

from PIL import Image

from decimal import Decimal

from rig_errors import RigError, decode_json
from studio_qa_contracts import MAX_BYTES, decimal_number, validate_rubric
from studio_qa_runner import measure_atlas

SUPPORTED_RULES = {'transparent_zero_rgb', 'core_component_count', 'cell_margin_bleed'}


def _read_rubric(path):
    info = os.stat(path)
    if not stat.S_ISREG(info.st_mode):
        raise RigError('STUDIO_QA_FILE', 'Rubric input must be a regular file.', stage='studio-qa')
    if info.st_size > MAX_BYTES:
        raise RigError('STUDIO_QA_LIMIT', 'Rubric exceeds the byte limit.', stage='studio-qa')
    with open(path, 'rb') as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise RigError('STUDIO_QA_LIMIT', 'Rubric exceeds the byte limit.', stage='studio-qa')
    document = decode_json(data, max_bytes=MAX_BYTES, parse_float=decimal_number)
    validate_rubric(document)
    return document


def _json_numbers(value):
    """Convert validated Decimal values to numbers json.dumps can emit."""
    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            return int(value)
        return float(value)
    if isinstance(value, dict):
        return {key: _json_numbers(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_json_numbers(child) for child in value]
    return value


def _json_exact_numbers(value):
    """Keep unsupported decimal limits exact and valid in a JSON report."""
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_exact_numbers(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_json_exact_numbers(child) for child in value]
    return value


def _active_cells(measurements):
    for state in measurements['states']:
        for cell in state['frames']:
            yield state['state'], cell


def _all_cells(measurements):
    for state in measurements['states']:
        for cell in state['frames'] + state['unused_cells']:
            yield state['state'], cell


def _evaluate_rule(rule, measurements):
    rule_id, name, threshold = rule['id'], rule['rule'], rule['threshold']
    if name not in SUPPORTED_RULES:
        threshold = _json_exact_numbers(threshold)
        return {'id': rule_id, 'rule_id': rule_id, 'rule': name, 'status': 'unsupported',
                'measurement': None, 'limit': threshold, 'cells': [], 'offending_cells': []}
    threshold = _json_numbers(threshold)

    offenders = []
    if name == 'transparent_zero_rgb':
        limit = threshold['max_pixels']
        cells = list(_all_cells(measurements))
        for state_id, cell in cells:
            value = cell['transparent_rgb_residue_pixels']
            if value > limit:
                offenders.append({'state': state_id, 'row': cell['row'], 'column': cell['column'],
                                  'measurement': value})
        cells = [
            {'state': state_id, 'row': cell['row'], 'column': cell['column'],
             'value': cell['transparent_rgb_residue_pixels']} for state_id, cell in cells]
        measurement = max((item['value'] for item in cells), default=0)
    elif name == 'core_component_count':
        low, high = threshold['min'], threshold['max']
        values = []
        for state_id, cell in _active_cells(measurements):
            value = cell['opaque_core_count']
            values.append({'state': state_id, 'row': cell['row'], 'column': cell['column'], 'value': value})
            if not low <= value <= high:
                offenders.append({'state': state_id, 'row': cell['row'], 'column': cell['column'],
                                  'measurement': value})
        cells = values
        measurement = {'count_by_cell': values}
        limit = {'min': low, 'max': high}
    else:
        limit = threshold['min_margin_px']
        margins = []
        for state_id, cell in _active_cells(measurements):
            bounds = cell['alpha_bounds']
            value = cell['alpha_margin_px']
            margins.append({'state': state_id, 'row': cell['row'], 'column': cell['column'],
                            'alpha_bounds': bounds, 'value': value})
            if value is None or value < limit:
                offenders.append({'state': state_id, 'row': cell['row'], 'column': cell['column'],
                                  'measurement': value, 'alpha_bounds': bounds})
        cells = margins
        finite_margins = [item['value'] for item in margins if item['value'] is not None]
        measurement = min(finite_margins) if finite_margins else None

    return {'id': rule_id, 'rule_id': rule_id, 'rule': name,
            'status': 'failed' if offenders else 'passed',
            'measurement': measurement, 'limit': limit, 'cells': cells,
            'offending_cells': offenders}


def evaluate_atlas(atlas_path, rubric_path, profile_path=None):
    """Return a JSON-ready evaluation. This never establishes visual approval."""
    rubric = _read_rubric(rubric_path)
    from profile_spec import load_profile

    profile = load_profile(profile_path)
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NONBLOCK', 0)
    descriptor = os.open(atlas_path, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise RigError('STUDIO_QA_FILE', 'Atlas input must be a regular file.', stage='studio-qa')
        with os.fdopen(descriptor, 'rb') as stream:
            descriptor = -1
            with Image.open(stream) as source:
                if getattr(source, 'n_frames', 1) != 1:
                    raise ValueError('atlas must be a single image')
                layout = profile['layout']
                expected = (layout['width'], layout['height'])
                if source.size != expected:
                    raise ValueError('atlas dimensions do not match profile layout')
                measurements = measure_atlas(source, profile)
                image = source.convert('RGBA')
    finally:
        if descriptor >= 0:
            os.close(descriptor)

    layout = profile['layout']
    width, height = layout['cell_width'], layout['cell_height']
    for state in measurements['states']:
        for cell in state['frames'] + state['unused_cells']:
            x0, y0, x1, y1 = cell['atlas_box']
            bounds = image.crop((x0, y0, x1, y1)).getchannel('A').getbbox()
            if bounds is not None:
                cell['alpha_bounds'] = list(bounds)
                cell['alpha_margin_px'] = min(bounds[0], bounds[1], width - bounds[2], height - bounds[3])
            else:
                cell['alpha_bounds'] = None
                cell['alpha_margin_px'] = None

    results = [_evaluate_rule(rule, measurements) for rule in rubric['rules']]
    status = ('failed' if any(item['status'] == 'failed' for item in results) else
              'unsupported' if any(item['status'] == 'unsupported' for item in results) else 'passed')
    return {'status': status, 'kind': 'studio-qa-atlas-report',
            'profile_id': measurements['profile_id'], 'atlas_size': measurements['atlas_size'],
            'evidence_scope': rubric['evidence_scope'], 'rules': results, 'findings': results,
            'meaning': 'Pixel measurements of the supplied atlas only; no visual approval is established.'}
