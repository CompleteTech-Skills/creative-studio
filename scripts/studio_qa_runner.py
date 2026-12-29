"""Read-only measurements of a 2D atlas; visual approval remains manual."""
from __future__ import annotations

from extract_strip_frames import connected_components
from inspect_frames import temporal_metrics
from profile_spec import load_profile
from PIL import Image


def _cell_measurements(cell, row, column, width, height):
    """Measure alpha and residue; boxes use cell-local, half-open coordinates."""
    data = cell.tobytes()
    residue = []
    edge = []
    occupied = 0
    for index in range(width * height):
        r, g, b, a = data[index * 4:index * 4 + 4]
        x, y = index % width, index // width
        if a:
            occupied += 1
            if x == 0 or x == width - 1 or y == 0 or y == height - 1:
                edge.append((x, y))
        elif r or g or b:
            residue.append((x, y))

    def bounds(points):
        if not points:
            return None
        return [min(p[0] for p in points), min(p[1] for p in points),
                max(p[0] for p in points) + 1, max(p[1] for p in points) + 1]

    cores = connected_components(cell, alpha_threshold=127)
    return {
        'row': row, 'column': column,
        'atlas_box': [column * width, row * height, (column + 1) * width, (row + 1) * height],
        'nontransparent_pixels': occupied,
        'transparent_rgb_residue_pixels': len(residue),
        'transparent_rgb_residue_bounds': bounds(residue),
        'edge_contact_pixels': len(edge), 'edge_contact_bounds': bounds(edge),
        'opaque_core_count': len(cores),
        'opaque_cores': [{'area': core['area'], 'bounds': list(core['bbox'])} for core in cores],
    }


def measure_atlas(atlas: Image.Image, profile=None):
    """Measure a Pillow image against a validated profile without modifying either.

    Core components use 8-connectivity and alpha > 127. All nonzero-alpha
    boundary pixels count as edge contact, counted once even at corners.
    """
    profile = load_profile(profile)
    layout = profile['layout']
    width, height = layout['cell_width'], layout['cell_height']
    if atlas.size != (layout['width'], layout['height']):
        raise ValueError('atlas dimensions do not match profile layout')
    image = atlas.convert('RGBA')
    states = []
    for row, spec in enumerate(profile['states']):
        frames, unused, images = [], [], []
        for column in range(layout['columns']):
            box = (column * width, row * height, (column + 1) * width, (row + 1) * height)
            cell = image.crop(box)
            measurement = _cell_measurements(cell, row, column, width, height)
            if column < spec['frames']:
                measurement['frame_index'] = column
                frames.append(measurement)
                # The crop is independent of the atlas. Ignore hidden color only for motion.
                if measurement['transparent_rgb_residue_pixels']:
                    transparent = cell.getchannel('A').point(lambda alpha: 255 if alpha == 0 else 0)
                    cell.paste((0, 0, 0, 0), mask=transparent)
                images.append(cell)
            else:
                unused.append(measurement)
        temporal, warnings = temporal_metrics(images, spec)
        mode = spec.get('playback', {}).get('mode', 'loop')
        if mode != 'loop':
            temporal['loop_delta'] = None
            temporal['thresholds']['computed_loop_delta'] = None
            warnings = [warning for warning in warnings if warning != 'loop discontinuity exceeds adjacent-frame change']
        states.append({'state': spec['id'], 'row': row, 'playback_mode': mode,
                       'frames': frames, 'unused_cells': unused,
                       'temporal': temporal, 'temporal_warnings': warnings})
    return {'profile_id': profile['id'], 'atlas_size': list(image.size), 'states': states,
            'evidence_scope': ('Pixel measurements of this supplied atlas only. Edge contact can indicate '
                               'clipping but cannot prove it; core counts do not determine intended anatomy. '
                               'No provenance, rubric verdict or visual approval is established; visual review remains manual.')}
