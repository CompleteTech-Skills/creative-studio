"""Derive regression rows from explicitly paired atlas, palette, rig and ledger inputs."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from PIL import Image

from extract_strip_frames import pixels
from studio_provenance_ledger import verify
from studio_qa_runner import measure_atlas
from profile_spec import load_profile

MAX_CHARACTERS = 64
MAX_PALETTE_COLORS = 256
MAX_ATLAS_PIXELS = 16 * 1024 * 1024
MAX_USED_CELLS = 4096
MAX_RUBRIC_FINDINGS = 256
MAX_TEXT_LENGTH = 4096


def _valid_text(value):
    return (isinstance(value, str) and 0 < len(value) <= MAX_TEXT_LENGTH
            and bool(value.strip()) and not any(0xd800 <= ord(char) <= 0xdfff for char in value))


def _palette(value):
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= MAX_PALETTE_COLORS:
        raise ValueError('reference_palette must be an explicit bounded list of colors')
    colors = []
    for color in value:
        if not isinstance(color, (list, tuple)) or len(color) not in (3, 4):
            raise ValueError('palette colors must be RGB or RGBA byte sequences')
        if any(type(channel) is not int or not 0 <= channel <= 255 for channel in color):
            raise ValueError('palette channels must be integer bytes')
        colors.append(tuple(color[:3]))
    return colors


def _load_image(value):
    if isinstance(value, Image.Image):
        if value.width * value.height > MAX_ATLAS_PIXELS:
            raise ValueError('atlas exceeds the pixel limit')
        return value.copy().convert('RGBA')
    if isinstance(value, (str, Path)):
        with Image.open(value) as source:
            if source.width * source.height > MAX_ATLAS_PIXELS:
                raise ValueError('atlas exceeds the pixel limit')
            return source.convert('RGBA')
    raise ValueError('atlas must be a Pillow image or image path')


def _load_rig(root):
    from rig_models import load_rig
    return load_rig(root)


def _explicit_path(value, name):
    if (not isinstance(value, (str, Path))
            or (isinstance(value, str) and not value.strip())):
        raise ValueError(f'{name} must be an explicitly provided nonempty path')


def _metrics(atlas, profile, reference_palette, rig_root):
    if not isinstance(profile, dict):
        _explicit_path(profile, 'profile')
    _explicit_path(rig_root, 'rig_root')
    profile_data = load_profile(profile)
    layout = profile_data['layout']
    cell_width, cell_height = layout['cell_width'], layout['cell_height']
    used_specs = [(state, state['frames']) for state in profile_data['states']]
    used_cells = sum(count for _, count in used_specs)
    if not 1 <= used_cells <= MAX_USED_CELLS:
        raise ValueError(f'profile must contain 1..{MAX_USED_CELLS} used frames')
    measured = measure_atlas(atlas, profile_data)
    image = atlas.convert('RGBA')
    palette = _palette(reference_palette)
    visible_count = 0
    distance_sum = 0.0
    colors = Counter()
    for row, (state, count) in enumerate(used_specs):
        for column in range(count):
            box = (column * cell_width, row * cell_height,
                   (column + 1) * cell_width, (row + 1) * cell_height)
            for pixel in pixels(image.crop(box)):
                if pixel[3] > 0:
                    colors[pixel[:3]] += 1
                    visible_count += 1
    # Denominator includes every declared used cell; unused cells cannot dilute occupancy.
    area_ratio = visible_count / (cell_width * cell_height * used_cells)
    if not visible_count:
        raise ValueError('atlas has no visible pixels in declared profile frames')
    # Mean nearest-color Euclidean RGB distance, normalized to [0, 1]; alpha-zero RGB is ignored.
    for rgb, frequency in colors.items():
        nearest_squared = min(sum((channel - ref[i]) ** 2
                                  for i, channel in enumerate(rgb)) for ref in palette)
        distance_sum += math.sqrt(nearest_squared) * frequency
    distance = distance_sum / visible_count / math.sqrt(3 * 255 ** 2)
    frame_values = []
    for state in measured['states']:
        temporal = state['temporal']
        if state['playback_mode'] == 'loop':
            frame_values.extend(temporal.get('adjacent_delta', []))
        else:
            frame_values.extend(pair['delta'] for pair in temporal.get('pairwise', []))
    if not frame_values:
        raise ValueError('profile must provide frame comparisons for frame_diff_variance')
    mean = sum(frame_values) / len(frame_values)
    variance = sum((value - mean) ** 2 for value in frame_values) / len(frame_values)
    rig = _load_rig(rig_root)
    if not isinstance(rig.skeleton.get('bones'), list):
        raise ValueError('native rig must provide a complete bone inventory')
    return {'bbox_area_ratio': area_ratio, 'palette_distance': distance,
            'frame_diff_variance': variance, 'mesh_count': len(rig.geometry.meshes),
            'bone_count': len(rig.skeleton['bones'])}


def measure_pack(characters):
    """Return deterministic compare_pack rows for explicit character pairings.

    Each record requires identity, atlas, profile, reference_palette, rig_root,
    ledger and provenance_root. rubric_failures is optional and preserved.
    """
    if not isinstance(characters, (list, tuple)) or not 1 <= len(characters) <= MAX_CHARACTERS:
        raise ValueError(f'characters must contain 1..{MAX_CHARACTERS} records')
    rows = []
    identities = set()
    required = {'identity', 'atlas', 'profile', 'reference_palette', 'rig_root', 'ledger', 'provenance_root'}
    for character in characters:
        if not isinstance(character, dict) or not required <= set(character):
            raise ValueError('each character requires identity, atlas, profile, reference_palette, rig_root, ledger and provenance_root')
        identity = character['identity']
        if not _valid_text(identity) or identity in identities:
            raise ValueError('character identities must be unique nonempty strings')
        identities.add(identity)
        atlas = _load_image(character['atlas'])
        metrics = _metrics(atlas, character['profile'], character['reference_palette'], character['rig_root'])
        provenance = verify(character['ledger'], character['provenance_root'])
        provenance_failures = ([] if provenance.get('status') == 'VALID' else
                               [f"provenance status: {provenance.get('status', 'invalid')}"])
        rubric = character.get('rubric_failures', [])
        if (not isinstance(rubric, list) or len(rubric) > MAX_RUBRIC_FINDINGS
                or any(not _valid_text(item) for item in rubric)):
            raise ValueError('rubric_failures must be a bounded list of nonempty strings')
        rows.append({'identity': identity, 'metrics': metrics,
                     'rubric_failures': list(rubric), 'provenance_failures': provenance_failures})
    return sorted(rows, key=lambda row: row['identity'])
