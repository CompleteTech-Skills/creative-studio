"""Synthesize procedural maps for supported metal and polymer presets.

Source recipes are artist selected estimates. Translation retains physical tile,
seed, metallic value and roughness center.
"""
from __future__ import annotations

from collections.abc import Mapping

from lookdev_procedural_textures import synthesize, texture_records, write_set
from pbr_library_contracts import validate_preset


def _bounded(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f'{name} must be in the supported range {low}..{high}.')
    return float(value)


def _whole(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f'{name} must be a whole number in the supported range {low}..{high}.')
    return value


def _parameters(values, allowed):
    if set(values) - set(allowed):
        raise ValueError('texture recipe has unsupported parameters.')


def _translate(preset, width):
    source = preset['texture_recipe']
    if not isinstance(source, Mapping):
        raise ValueError('texture_recipe must be an object.')
    params = source.get('parameters', {})
    if not isinstance(params, Mapping):
        raise ValueError('texture recipe parameters must be an object.')
    tile = _bounded(source.get('tile_size_meters'), 'tile_size_meters', 1e-6, 1e4)
    seed = _whole(source.get('seed'), 'seed', 0, 2**32 - 1)
    metallic, roughness = preset['metallic'], preset['roughness']
    # Keep the preset's linear-sRGB base color; the recipe controls relief and
    # roughness without replacing its material identity with a pattern default.
    color = list(preset['base_color_linear'])
    base = dict(seed=seed, tile_size_meters=tile, color_low=color, color_high=color)
    # Four texels is the source generator's minimum resolvable feature width.
    low, high = max(.02, roughness - .04), min(1., roughness + .04)

    def feature_count(physical_size, name):
        size = _bounded(physical_size, name, 1e-9, 1e4)
        # The estimate maps physical feature spacing to one procedural cell.
        return _whole(max(2, round(tile / size)), name + ' feature count', 2, 1024)

    source_pattern = source.get('pattern')
    if source_pattern in ('micro_brush', 'polish_marks'):
        _parameters(params, {'spacing_meters', 'depth_meters', 'roughness_variation'})
        spacing = _bounded(params.get('spacing_meters'), 'spacing_meters', 1e-9, 1e4)
        relief = _bounded(params.get('depth_meters'), 'depth_meters', 0, 10)
        variation = _bounded(params.get('roughness_variation', 0), 'roughness_variation', 0, .5)
        return 'brushed_metal', base | {'parameters': {
            # Scale the estimate to the supported range while retaining sensitivity
            # to physical spacing; raster size is raised to the generator minimum.
            'strands': _whole(max(64, round(tile / spacing / 4)),
                              'spacing_meters feature count', 4, 1024),
            'roughness_low': max(.02, roughness - variation / 2),
            'roughness_high': min(1., roughness + variation / 2), 'relief_meters': relief}}
    if source_pattern in ('grain', 'cast_grain', 'patina'):
        feature = 'patch_size_meters' if source_pattern == 'patina' else 'grain_size_meters'
        _parameters(params, {feature, 'depth_meters', 'roughness_variation'})
        cells = feature_count(params.get(feature), feature)
        relief = _bounded(params.get('depth_meters'), 'depth_meters', 0, 10)
        variation = _bounded(params.get('roughness_variation', 0), 'roughness_variation', 0, .5)
        return 'micro_noise', base | {'parameters': {
            'cells': cells, 'contrast': 2., 'relief_meters': relief,
            'roughness_low': max(.02, roughness - variation / 2),
            'roughness_high': min(1., roughness + variation / 2),
            'metallic_low': metallic, 'metallic_high': metallic}}
    if source_pattern == 'stipple':
        _parameters(params, {'dots_per_tile', 'depth_meters'})
        count = _whole(params.get('dots_per_tile'), 'dots_per_tile', 1, 1024)
        relief = _bounded(params.get('depth_meters'), 'depth_meters', 0, 10)
        return 'micro_noise', base | {'parameters': {
            'cells': max(2, round(count ** .5)),
            'contrast': min(64., max(.1, count / 50)), 'relief_meters': relief,
            'roughness_low': low, 'roughness_high': high,
            'metallic_low': metallic, 'metallic_high': metallic}}
    if source_pattern == 'twill':
        _parameters(params, {'threads_per_tile', 'over_under'})
        threads = _whole(params.get('threads_per_tile'), 'threads_per_tile', 1, 512)
        over = _whole(params.get('over_under'), 'over_under', 1, 16)
        # The source pattern's thread count is an estimate. The generator needs
        # at least 16; scale it up to that minimum and keep a weave repeat.
        repeat = over + 1
        threads = max(16, threads)
        threads = ((threads + repeat - 1) // repeat) * repeat
        threads = _whole(threads, 'weave thread count', 16, 512)
        return 'woven_fabric', base | {'parameters': {
            'warp_threads': threads, 'weft_threads': threads, 'over': over, 'under': 1,
            'step': min(31, over), 'roughness_low': low, 'roughness_high': high,
            'metallic_low': metallic, 'metallic_high': metallic}}
    raise ValueError(f'Unsupported preset texture pattern: {source_pattern!r}.')


def generate_preset_maps(preset, *, width=32, height=32, folder='', created_at=None):
    """Validate and synthesize a preset, returning (spec, maps, records).

    A preset without a recipe raises ValueError, making missing texture intent
    explicit to callers.
    """
    validate_preset(preset)
    if preset['texture_recipe'] is None:
        raise ValueError('preset has no texture recipe')
    if type(width) is not int or not 16 <= width <= 4096:
        raise ValueError('width must be an integer from 16 through 4096')
    if type(height) is not int or not 16 <= height <= 4096:
        raise ValueError('height must be an integer from 16 through 4096')
    pattern, options = _translate(preset, width)
    params = options['parameters']
    raster_width = max(width, 4 * max(params.get(k, 0) for k in
                                      ('streaks', 'columns', 'warp_threads', 'cells')))
    raster_height = max(height, 4 * max(params.get(k, 0) for k in
                                       ('strands', 'rows', 'weft_threads', 'cells')))
    spec, maps = synthesize(pattern, width=raster_width, height=raster_height, **options)
    records = texture_records(spec, maps, preset['id'], folder=folder, created_at=created_at)
    return spec, maps, records


def publish_preset_maps(preset, destination, *, width=32, height=32, folder='', created_at=None):
    """Publish only after validation, synthesis and record validation succeed."""
    _, maps, records = generate_preset_maps(
        preset, width=width, height=height, folder=folder, created_at=created_at)
    write_set(destination, maps, records)
    return records


__all__ = ['generate_preset_maps', 'publish_preset_maps', 'validate_preset', 'texture_records']
