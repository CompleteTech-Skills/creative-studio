"""Write seamless procedural PBR texture sets from a seed; no image pack, model or network is used.

With synthesize(), one recipe gives the same pixels on every run and platform. Patterns use integer
hashing and the IEEE operations + - * / sqrt. Fixed thresholds convert linear
colors to 8-bit sRGB. The separate generate_texture_set() fixture API uses
NumPy random phases and duplicates boundary samples. NumPy and Pillow load only when textures are made.
"""
from __future__ import annotations

import argparse
from collections import namedtuple
from collections.abc import Mapping
from datetime import datetime
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys

# Keep script-only imports local so the fixture can also be used from the checkout root.

# Raise this whenever a recipe gives different pixels than before.
VERSION = '1.0.1'
GENERATOR = 'lookdev_procedural_textures'
MIN_SIZE, MAX_SIZE = 16, 4096
# A base feature narrower than this many texels would alias into noise.
FEATURE_TEXELS = 4
# Keeps the blue channel of every normal above 128, so no normal points into the surface.
MAX_RELIEF_TEXELS = 128
BAND_ROWS = 256
UNKNOWN = 'NOASSERTION'

Parameter = namedtuple('Parameter', 'default minimum maximum whole meaning', defaults=(False, ''))
Pattern = namedtuple('Pattern', 'summary tile_size_meters color_low color_high parameters')
MapKind = namedtuple('MapKind', 'role encoding channels')
TextureMap = namedtuple('TextureMap', 'png pixels_sha256 edge_delta recipe_sha256 key png_sha256 synthesis_sha256')

MAPS = {'base_color': MapKind('base-color', 'srgb', 3), 'normal': MapKind('normal', 'data', 3),
        'roughness': MapKind('roughness', 'data', 1), 'metallic': MapKind('metallic', 'data', 1),
        'height': MapKind('height', 'data', 1), 'ao': MapKind('occlusion', 'data', 1)}


def _count(default, maximum, meaning, minimum=1):
    return Parameter(default, minimum, maximum, True, meaning)


def _share(default, meaning, minimum=0, maximum=1):
    return Parameter(default, minimum, maximum, False, meaning)


def _pattern(summary, tile, low, high, relief, roughness, metallic, **parameters):
    """Add the parameters that every pattern has."""
    return Pattern(summary, tile, low, high, dict(
        parameters,
        relief_meters=Parameter(relief, 0, 10, False, 'Real height difference between height 0 and 1.'),
        roughness_low=_share(roughness[0], 'Roughness where the tone is 0.'),
        roughness_high=_share(roughness[1], 'Roughness where the tone is 1.'),
        metallic_low=_share(metallic[0], 'Metallic where the tone is 0.'),
        metallic_high=_share(metallic[1], 'Metallic where the tone is 1.'),
        ao_radius=_share(.03125, 'Reach of the cavity shading, as a share of the tile width.', 0, .0625)))


PATTERNS = {
    'brushed_metal': _pattern(
        'Fine scratches along U; the tone follows the scratches.', .05, (.5, .5, .5), (.62, .62, .62),
        5e-5, (.42, .28), (1, 1),
        strands=_count(64, 1024, 'Scratch rows across V.'),
        streaks=_count(4, 256, 'Scratch lengths along U.'),
        octaves=_count(3, 8, 'Noise layers, each twice as fine as the one before.'),
        gain=_share(.6, 'Weight of each layer relative to the one before.')),
    'grid_tile': _pattern(
        'Rectangular tiles with joints; the tone is 0 in the joint.', .6, (.18, .17, .16), (.62, .6, .56),
        2e-3, (.85, .25), (0, 0),
        columns=_count(4, 256, 'Tiles along U.'), rows=_count(4, 256, 'Tiles along V.'),
        gap=_share(.012, 'Joint width, as a share of the tile width of the texture.', 0, .5),
        bevel=_share(.006, 'Edge slope width as a fraction of texture width, with a minimum of one texel.', 0, .25),
        variation=_share(.12, 'How far single tiles may darken.')),
    'wood_grain': _pattern(
        'Straight grain along U; the tone is 0 in the dark latewood.', .5, (.16, .075, .03), (.5, .29, .14),
        1e-3, (.62, .45), (0, 0),
        rings=_count(10, 512, 'Growth rings across V.'),
        waviness=_share(.9, 'How far rings wander, in ring widths.', 0, 4),
        wave_cells=_count(3, 64, 'Bends along U and V.'),
        fibers=_count(96, 1024, 'Fine fibers across V.'),
        fiber_strength=_share(.3, 'Weight of the fibers against the rings.')),
    'woven_fabric': _pattern(
        'Warp threads along V over weft threads along U; the tone is 1 on the warp.', .02,
        (.55, .52, .45), (.62, .59, .52), 4e-4, (.85, .85), (0, 0),
        warp_threads=_count(16, 512, 'Threads side by side along U.'),
        weft_threads=_count(16, 512, 'Threads side by side along V.'),
        over=_count(1, 16, 'Consecutive warps on top per repeat across each weft row.'),
        under=_count(1, 16, 'Consecutive warps underneath per repeat across each weft row.'),
        step=_count(1, 31, 'Warp positions to shift the repeat to the right on each new weft row.', 0),
        coverage=_share(.92, 'Thread width as a share of the thread spacing.', .25, 1),
        variation=_share(.15, 'How far single threads may differ in tone.')),
    'micro_noise': _pattern(
        'Layered noise for concrete, stone, cast surfaces and patches.', .5, (.3, .29, .27), (.5, .49, .46),
        5e-3, (.9, .7), (0, 0),
        cells=_count(8, 1024, 'Largest blobs along U and V.'),
        octaves=_count(5, 8, 'Noise layers, each twice as fine as the one before.'),
        gain=_share(.55, 'Weight of each layer relative to the one before.'),
        contrast=_share(1.6, 'Above 1 the noise separates into patches.', 0, 64),
        bias=_share(0, 'Moves the balance toward tone 0 (negative) or tone 1.', -1, 1)),
}


def _check(condition, code, message, asset=None, **details):
    from rig_errors import require

    require(condition, 'PROC_TEXTURE_' + code, message, stage='lookdev', asset=asset, **details)


def _libraries():
    try:
        import numpy
        from PIL import Image
    except ImportError as exc:
        from rig_errors import RigError

        raise RigError('PROC_TEXTURE_DEPENDENCY', 'Making textures needs NumPy and Pillow; '
                       'install requirements-rig-test.txt.', stage='lookdev') from exc
    return numpy, Image


def _number(value, minimum, maximum, name, *, whole=False):
    # NaN fails the comparison, and Python compares even huge integers with the bounds exactly.
    valid = (isinstance(value, (int, float)) and not isinstance(value, bool) and minimum <= value <= maximum
             and (not whole or value == int(value)))
    _check(valid, 'NUMBER', 'Expected a ' + ('whole ' if whole else '') + 'number in the supported range.', name,
           expected=[minimum, maximum])
    # One spelling per value, so that equal recipes have equal digests. Adding 0.0 removes a negative zero.
    return int(value) if whole else float(value) + 0.0


def _color(value, name):
    _check(isinstance(value, (list, tuple)) and len(value) == 3, 'COLOR', 'Expected three linear-sRGB values.', name)
    return [_number(channel, 0, 1, name) for channel in value]


def _grid_bevel(values, width):
    return max(values['bevel'], 1 / width)


def _grid_sample_margin(size, count, width):
    """Distance to the nearest joint at the best sample in the worst placed tile."""
    # Twice the center position, in units of 1/count texels. Keep the
    # rounding error integral until converting to a share of the width.
    offsets = ((2 * i + 1) * size % (2 * count) for i in range(count))
    error = max(min(offset, 2 * count - offset) for offset in offsets)
    return (size - error) / (2 * count * width)


def recipe(pattern, *, width=512, height=512, seed=0, tile_size_meters=None, parameters=None,
           color_low=None, color_high=None):
    """Check the arguments and return the complete recipe, defaults included. No image library is needed."""
    _check(isinstance(pattern, str) and pattern in PATTERNS, 'PATTERN', 'Unknown pattern.', 'pattern',
           expected=list(PATTERNS))
    chosen = PATTERNS[pattern]
    width, height = (_number(value, MIN_SIZE, MAX_SIZE, name, whole=True)
                     for name, value in (('width', width), ('height', height)))
    parameters = {} if parameters is None else parameters
    _check(isinstance(parameters, dict) and set(parameters) <= set(chosen.parameters), 'PARAMETER',
           'A parameter does not belong to this pattern.', 'parameters', expected=sorted(chosen.parameters))
    values = {name: _number(parameters.get(name, item.default), item.minimum, item.maximum, name, whole=item.whole)
              for name, item in chosen.parameters.items()}
    result = dict(
        generator=GENERATOR, version=VERSION, pattern=pattern, width=width, height=height,
        seed=_number(seed, 0, 2**32 - 1, 'seed', whole=True),
        tile_size_meters=_number(chosen.tile_size_meters if tile_size_meters is None else tile_size_meters,
                                 1e-6, 1e4, 'tile_size_meters'),
        color_low=_color(chosen.color_low if color_low is None else color_low, 'color_low'),
        color_high=_color(chosen.color_high if color_high is None else color_high, 'color_high'),
        parameters=values)

    def fits(name, size):
        _check(values[name] * FEATURE_TEXELS <= size, 'RESOLUTION',
               'The texture is too small for this many features; use fewer or a larger size.', name,
               expected=size // FEATURE_TEXELS, observed=values[name])

    for name in ('streaks', 'columns', 'wave_cells', 'warp_threads', 'cells'):
        if name in values:
            fits(name, width)
    for name in ('strands', 'rows', 'rings', 'wave_cells', 'fibers', 'weft_threads', 'cells'):
        if name in values:
            fits(name, height)
    if pattern == 'grid_tile':
        smallest = min(1 / values['columns'], height / width / values['rows'])
        margin = values['gap'] / 2 + _grid_bevel(values, width)
        _check(2 * margin < smallest
               and margin <= _grid_sample_margin(width, values['columns'], width)
               and margin <= _grid_sample_margin(height, values['rows'], width), 'GAP',
               'Joint and bevels leave no flat tile.', 'gap')
    if pattern == 'woven_fabric':
        repeat = values['over'] + values['under']
        _check(values['warp_threads'] % repeat == 0 and values['step'] * values['weft_threads'] % repeat == 0,
               'REPEAT', 'The weave does not close: warp_threads, and step times weft_threads, must be '
               'multiples of over plus under.', 'warp_threads', expected=repeat)
    limit = MAX_RELIEF_TEXELS * result['tile_size_meters'] / width
    _check(values['relief_meters'] <= limit, 'RELIEF', 'The relief is too steep for this resolution; '
           'lower relief_meters or raise tile_size_meters.', 'relief_meters', expected=limit)
    return result


# Linear light at each half-code boundary (n - 0.5) / 255 for n = 1..255.
# The inverse sRGB curve is rounded to binary64 once, offline. See
# test_srgb_thresholds_match_the_inverse_curve for the reference calculation.
_SRGB_THRESHOLDS = (
    0.00015176349177441876, 0.00045529047532325625, 0.0007588174588720937, 0.0010623444424209313, 0.0013658714259697686,
    0.0016693984095186062, 0.0019729253930674436, 0.002276452376616281, 0.0025799793601651187, 0.0028835063437139563,
    0.0031883009044305307, 0.003509259349581229, 0.0038483149330964255, 0.004205748030104946, 0.004581832740528378,
    0.004976837250274022, 0.005391024159806378, 0.005824650784040896, 0.006277969426914104, 0.006751227633498622,
    0.007244668422128917, 0.007758530498667859, 0.008293048454762324, 0.008848452951698497, 0.009424970891266087,
    0.010022825574869033, 0.010642236851973573, 0.011283421258858294, 0.011946592148522126, 0.01263195981251186,
    0.013339731595349031, 0.014070112002164466, 0.014823302800086412, 0.015599503113873269, 0.016398909516233674,
    0.0172217161132341, 0.018068114625156378, 0.018938294463134067, 0.019832442801866853, 0.020750744648685503,
    0.021693382909216234, 0.022660538449872057, 0.023652390157379497, 0.024669114995532, 0.02571088805934576,
    0.02677788262677978, 0.027870270208169255, 0.02898822059350997, 0.030131901897720904, 0.03130148060400286,
    0.03249712160540221, 0.03371898824468107, 0.03496724235258794, 0.03624204428461637, 0.0375435529563331,
    0.03887192587735157, 0.04022731918402183, 0.04160988767090287, 0.0430197848210794, 0.04445716283538091,
    0.045922172660557446, 0.04741496401646279, 0.04893568542229297, 0.05048448422192487, 0.052061506608397194,
    0.05366689764757337, 0.055300801301023834, 0.05696336044816294, 0.05865471690767354, 0.06037501145825081,
    0.06212438385869472, 0.06390297286737921, 0.0657109162611246, 0.06754835085349804, 0.06941541251256608,
    0.07131223617812141, 0.07323895587840543, 0.07519570474634667, 0.07718261503533431, 0.079199818134545,
    0.08124744458384038, 0.08332562408825164, 0.085434485532067, 0.0875741569925368, 0.08974476575321061,
    0.09194643831691976, 0.09417930041841838, 0.09644347703669502, 0.09873909240696692, 0.10106627003236779,
    0.10342513269534022, 0.10581580246874268, 0.10823840072668098, 0.11069304815507362, 0.11317986476196004,
    0.1156989698875601, 0.11825048221409341, 0.12083451977536606, 0.12345119996613242, 0.12610063955123932,
    0.1287829546745594, 0.13149826086772048, 0.13424667305863716, 0.13702830557985105, 0.1398432721766851,
    0.14269168601521828, 0.14557365969008557, 0.14848930523210868, 0.1514387341157627, 0.15442205726648323,
    0.15743938506781888, 0.16049082736843368, 0.1635764934889634, 0.16669649222873034, 0.1698509318723205,
    0.17303992019602685, 0.1762635644741625, 0.1795219714852476, 0.18281524751807324, 0.18614349837764557,
    0.18950682939101374, 0.19290534541298454, 0.19633915083172687, 0.19980834957426888, 0.2033130451118906,
    0.206853340465415, 0.21042933821039972, 0.21404114048223244, 0.21768884898113217, 0.22137256497705868,
    0.22509238931453274, 0.22884842241736905, 0.23264076429332445, 0.2364695145386629, 0.24033477234264,
    0.24423663649190822, 0.24817520537484553, 0.25215057698580884, 0.25616284892931374, 0.2602121184241433,
    0.26429848230738645, 0.26842203703840817, 0.2725828787027534, 0.27678110301598513, 0.28101680532745965,
    0.2852900806240388, 0.28960102353374223, 0.29394972832933935, 0.29833628893188435, 0.3027607989141932,
    0.3072233515042661, 0.311724039588655, 0.31626295571577834, 0.3208401920991836, 0.32545584062075916,
    0.3301099928338964, 0.33480273996660287, 0.3395341729245681, 0.34430438229418253, 0.34911345834551083,
    0.3539614910352206, 0.358848570009467, 0.3637747846067348, 0.368740223860638, 0.3737449765026788,
    0.3787891309649657, 0.3838727753828925, 0.38899599759777825, 0.39415888515946956, 0.39936152532890534,
    0.4046040050806453, 0.40988641110536267, 0.41520882981230184, 0.4205713473317014, 0.4259740495171839,
    0.43141702194811204, 0.43690034993191285, 0.44242411850636965, 0.44798841244188314, 0.4535933162437015,
    0.45923891415412066, 0.464925290154655, 0.4706525279681791, 0.4764207110610407, 0.4822299226451467,
    0.48808024568002034, 0.4939717628748329, 0.4999045566904078, 0.5058787093411996, 0.511894302797247,
    0.5179514187861012, 0.5240501387947287, 0.5301905440713919, 0.5363727156275035, 0.5425967342394596,
    0.548862680450449, 0.5551706345722391, 0.5615206766869422, 0.5679128866487572, 0.5743473440856915,
    0.5808241284012619, 0.5873433187761735, 0.5939049941699805, 0.6005092333227248, 0.6071561147565556,
    0.613845716777331, 0.6205781174761987, 0.6273533947311589, 0.6341716262086089, 0.6410328893648691,
    0.647937261447692, 0.6548848194977526, 0.6618756403501223, 0.6689098006357256, 0.6759873767827806,
    0.6831084450182221, 0.690273081369109, 0.6974813616640163, 0.7047333615344105, 0.7120291564160101,
    0.719368821550131, 0.7267524319850168, 0.734180062577154, 0.7416517879925731, 0.7491676827081358,
    0.7567278210128071, 0.7643322770089145, 0.7719811246133927, 0.7796744375590163, 0.787412289395617,
    0.7951947534912902, 0.8030219030335867, 0.8108938110306931, 0.8188105503125995, 0.826772193532254,
    0.8347788131667057, 0.8428304815182367, 0.8509272707154805, 0.85906925271453, 0.867256499300034,
    0.8754890820862817, 0.8837670725182769, 0.8920905418728011, 0.9004595612594652, 0.9088742016217514,
    0.9173345337380436, 0.9258406282226487, 0.9343925555268064, 0.9429903859396901, 0.9516341895893966,
    0.9603240364439273, 0.9690599963121588, 0.9778421388448043, 0.9866705335353662, 0.9955452497210775,
)


class _Field:
    """Evaluate one recipe at any integer texel position, also outside the texture.

    Positions are never wrapped here. A pattern repeats because its own arithmetic
    does, so comparing position 0 with position `width` is a real seam check.
    """

    def __init__(self, np, spec):
        self.np, self.spec, self.values = np, spec, spec['parameters']
        self.width, self.height = spec['width'], spec['height']
        self.pattern = getattr(self, '_' + spec['pattern'])

    def _hash(self, channel, row, column):
        """Uniform values in [0, 1) from integers, by the splitmix64 finalizer."""
        np = self.np
        state = np.array([self.spec['seed'] + (channel << 32)], np.uint64)
        for part in (row, column):
            state = (state ^ np.asarray(part).astype(np.uint64)) + np.uint64(0x9E3779B97F4A7C15)
            state = (state ^ (state >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            state = (state ^ (state >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            state = state ^ (state >> np.uint64(31))
        return (state >> np.uint64(11)).astype(np.float64) * 2.0**-53

    @staticmethod
    def _cells(position, cells, size):
        """Cell number and position inside the cell. The division is exact up to one rounding."""
        scaled = position * cells
        return scaled // size, (scaled % size) / size

    @staticmethod
    def _smooth(value):
        return value * value * (3 - 2 * value)

    def _noise(self, channel, y, x, rows, columns):
        """Smooth lattice noise that repeats with the texture."""
        np = self.np
        row, down = self._cells(y, rows, self.height)
        column, along = self._cells(x, columns, self.width)
        needed = np.unique(np.concatenate((row, row + 1)))
        lattice = self._hash(channel, (needed % rows)[:, None], np.arange(columns)[None])
        left, right = lattice[:, column % columns], lattice[:, (column + 1) % columns]
        lines = left + (right - left) * self._smooth(along)
        index = np.searchsorted(needed, row)
        return lines[index] + (lines[index + 1] - lines[index]) * self._smooth(down)[:, None]

    def _layers(self, channel, y, x, rows, columns, octaves, gain):
        total, weights, weight = 0.0, 0.0, 1.0
        for octave in range(octaves):
            # A layer finer than two texels per cell cannot be drawn; its average stands in for it.
            visible = max(rows * 2 / self.height, columns * 2 / self.width) <= 1
            total = total + weight * (self._noise(channel + octave, y, x, rows, columns) if visible else .5)
            weights, weight, rows, columns = weights + weight, weight * gain, rows * 2, columns * 2
        return total / weights

    def _brushed_metal(self, y, x):
        value = self.values
        tone = self._layers(16, y, x, value['strands'], value['streaks'], value['octaves'], value['gain'])
        return tone, tone

    def _micro_noise(self, y, x):
        value = self.values
        noise = self._layers(16, y, x, value['cells'], value['cells'], value['octaves'], value['gain'])
        tone = self.np.clip((noise - .5) * value['contrast'] + .5 + value['bias'], 0, 1)
        return tone, tone

    def _grid_tile(self, y, x):
        np, value = self.np, self.values
        row, down = self._cells(y, value['rows'], self.height)
        column, along = self._cells(x, value['columns'], self.width)
        # Distances to the middle of the nearest joint, as shares of the texture width.
        across = np.minimum(along, 1 - along) / value['columns']
        up = np.minimum(down, 1 - down) * (self.height / self.width) / value['rows']
        distance = np.minimum(across[None], up[:, None])
        bevel = _grid_bevel(value, self.width)
        surface = self._smooth(np.clip((distance - value['gap'] / 2) / bevel, 0, 1))
        shade = self._hash(1, (row % value['rows'])[:, None], (column % value['columns'])[None])
        return surface, surface * (1 - value['variation'] * shade)

    def _wood_grain(self, y, x):
        np, value = self.np, self.values
        ring, inside = self._cells(y, value['rings'], self.height)
        bends = self._noise(1, y, x, value['wave_cells'], value['wave_cells'])
        moved = inside[:, None] + value['waviness'] * (bends - .5)
        whole = np.floor(moved)
        inside, ring = moved - whole, ring[:, None] + whole.astype(np.int64)
        # Latewood darkens slowly over a ring and ends quickly at the next one.
        late = np.minimum(inside / .85, 1)
        late = late * late * (1 - self._smooth(np.clip((inside - .85) / .15, 0, 1)))
        tone = 1 - late * (.6 + .4 * self._hash(2, ring % value['rings'], 0))
        fibers = self._layers(16, y, x, value['fibers'], value['wave_cells'], 2, .5)
        strength = value['fiber_strength']
        tone = fibers if strength == 1 else tone + (fibers - tone) * strength
        return tone, tone

    def _woven_fabric(self, y, x):
        np, value = self.np, self.values
        repeat = value['over'] + value['under']
        weft, down = self._cells(y, value['weft_threads'], self.height)
        warp, along = self._cells(x, value['warp_threads'], self.width)
        warp, along, weft, down = warp[None], along[None], weft[:, None], down[:, None]

        def warp_on_top(i, j):
            return ((i - value['step'] * j) % repeat < value['over']).astype(np.float64)

        def lift(position, here, before, after):
            """Follow one thread from the middle of a crossing to the middle of the next one."""
            first, second = np.where(position < .5, before, here), np.where(position < .5, here, after)
            return first + (second - first) * self._smooth(np.where(position < .5, position + .5, position - .5))

        def thread(raised, position):
            side = (position - .5) * 2 / value['coverage']
            crown = np.sqrt(np.maximum(1 - side * side, 0))
            return np.where(np.abs(side) < 1, .35 + .45 * raised + .2 * crown, 0)

        here = warp_on_top(warp, weft)
        warp_height = thread(lift(down, here, warp_on_top(warp, weft - 1), warp_on_top(warp, weft + 1)), along)
        weft_height = thread(1 - lift(along, here, warp_on_top(warp - 1, weft), warp_on_top(warp + 1, weft)), down)
        shade = value['variation']
        warp_tone = 1 - shade * self._hash(1, 0, warp % value['warp_threads'])
        weft_tone = shade * self._hash(2, 0, weft % value['weft_threads'])
        return np.maximum(warp_height, weft_height), np.where(warp_height >= weft_height, warp_tone, weft_tone)


# Eight directions as (row, column, length of the step).
_DIRECTIONS = tuple((row, column, 1.0 if 0 in (row, column) else 1.4142135623730951)
                    for row in (-1, 0, 1) for column in (-1, 0, 1) if (row, column) != (0, 0))


def _band(np, spec, field, first, last):
    """8-bit maps for rows first..last-1 and columns 0..width inclusive."""
    values = spec['parameters']
    radius = values['ao_radius']
    reach = max(1, int(radius * spec['width'])) if radius else 0
    halo = max(1, reach)  # The normal derivatives always need adjacent texels.
    rows, columns = np.arange(first - halo, last + halo), np.arange(-halo, spec['width'] + 1 + halo)
    surface, tone = field.pattern(rows, columns)
    surface, tone = np.clip(surface, 0, 1), np.clip(tone, 0, 1)[halo:-halo, halo:-halo]

    def shifted(row, column):
        return surface[halo + row:surface.shape[0] - halo + row, halo + column:surface.shape[1] - halo + column]

    def codes(value):
        return np.rint(value * 255).astype(np.uint8)

    # Reconstructing high as low + (high - low) can cross a rounding boundary.
    at_high = tone == 1

    def blend(low, high):
        return np.where(at_high, high, low + tone * (high - low))

    def scalar(name):
        return codes(blend(values[name + '_low'], values[name + '_high']))

    here = shifted(0, 0)
    # Height differences become slopes: real relief over the real size of one texel.
    steepness = values['relief_meters'] / (spec['tile_size_meters'] / spec['width'])
    right = (shifted(0, -1) - shifted(0, 1)) * (steepness / 2)
    # Image rows go down, and the green channel of an OpenGL normal map points up.
    up = (shifted(1, 0) - shifted(-1, 0)) * (steepness / 2)
    length = np.sqrt(right * right + up * up + 1)
    normal = np.stack((right / length, up / length, 1 / length), axis=-1)

    # Cavity shading: the share of cosine-weighted sky above the horizon in each direction.
    if reach:
        sky = np.zeros_like(here)
        for row, column, unit in _DIRECTIONS:
            horizon, distance = np.zeros_like(here), 1
            while distance <= reach:
                rise = (shifted(row * distance, column * distance) - here) * (steepness / (unit * distance))
                horizon = np.maximum(horizon, rise)
                distance *= 2
            sky += 1 / (1 + horizon * horizon)
        ao = codes(sky / len(_DIRECTIONS))
    else:
        ao = np.full(here.shape, 255, dtype=np.uint8)

    thresholds = np.array(_SRGB_THRESHOLDS)
    color = np.stack([np.searchsorted(thresholds, blend(low, high), side='right')
                      for low, high in zip(spec['color_low'], spec['color_high'])], axis=-1).astype(np.uint8)
    return dict(base_color=color, normal=codes(normal * .5 + .5), roughness=scalar('roughness'),
                metallic=scalar('metallic'), height=codes(here), ao=ao)


def _synthesis_digest(key, recipe_hash, pixel_hash, png_hash):
    """Bind the map's role and recipe to both representations of its pixels."""
    from lookdev_contracts import canonical_bytes

    return hashlib.sha256(canonical_bytes([key, recipe_hash, pixel_hash, png_hash])).hexdigest()


def synthesize(pattern, **options):
    """Return (recipe, {map name: TextureMap}); see recipe() for the options."""
    spec = recipe(pattern, **options)
    np, image = _libraries()
    width, height, field = spec['width'], spec['height'], _Field(np, spec)
    pixels = {name: np.empty((height, width) + (() if kind.channels == 1 else (kind.channels,)), np.uint8)
              for name, kind in MAPS.items()}
    seams, top = dict.fromkeys(MAPS, 0), None

    def compare(name, first, second):
        seams[name] = max(seams[name], int(np.abs(first.astype(np.int16) - second.astype(np.int16)).max()))

    # One row and one column more than needed: they must repeat the first ones exactly.
    for start in range(0, height + 1, BAND_ROWS):
        end = min(start + BAND_ROWS, height + 1)
        band = _band(np, spec, field, start, end)
        top = top or {name: value[0].copy() for name, value in band.items()}
        for name, value in band.items():
            compare(name, value[:, 0], value[:, width])
            if end == height + 1:
                compare(name, top[name], value[-1])
            pixels[name][start:end] = value[:height - start, :width]
    _check(not any(seams.values()), 'SEAM', 'Internal error: the texture does not repeat.', spec['pattern'])

    digest = _recipe_digest(recipe_text(spec))
    result = {}
    for name, value in pixels.items():
        stream = io.BytesIO()
        image.fromarray(value).save(stream, format='PNG', compress_level=6)
        png = stream.getvalue()
        pixel_hash = hashlib.sha256(value).hexdigest()
        png_hash = hashlib.sha256(png).hexdigest()
        result[name] = TextureMap(png, pixel_hash, seams[name], digest, name, png_hash,
                                  _synthesis_digest(name, digest, pixel_hash, png_hash))
    return spec, result


def recipe_text(spec):
    """The recipe as one line of canonical JSON, as it is stored in every texture record."""
    from lookdev_contracts import canonical_bytes
    from rig_errors import RigError

    try:
        return canonical_bytes(spec).decode('utf-8').rstrip('\n')
    except (TypeError, ValueError, OverflowError):
        raise RigError('PROC_TEXTURE_RECIPE', 'Expected a JSON texture recipe.', stage='lookdev') from None


def _recipe_digest(description):
    return hashlib.sha256(description.encode('utf-8')).hexdigest()


def _text(value, limit, name):
    _check(isinstance(value, str) and 0 < len(value) <= limit and value.isprintable(), 'TEXT',
           'Expected one line of printable text.', name, expected=limit)
    return value


def _checked_maps(maps):
    images = dict(maps) if isinstance(maps, Mapping) else {}
    _check(images.keys() == MAPS.keys(), 'MAP', 'Expected one image for each of the six maps.')
    for key, item in images.items():
        _check(isinstance(item, TextureMap) and isinstance(item.key, str) and item.key == key, 'MAP',
               'Expected a synthesized map under its original key.')
        hashes = item.recipe_sha256, item.pixels_sha256, item.png_sha256
        _check(type(item.edge_delta) is int and item.edge_delta == 0 and isinstance(item.png, bytes)
               and all(isinstance(h, str) and re.fullmatch('[0-9a-f]{64}', h) for h in hashes)
               and isinstance(item.synthesis_sha256, str) and _synthesis_digest(key, *hashes) == item.synthesis_sha256
               and hashlib.sha256(item.png).hexdigest() == item.png_sha256,
               'MAP', 'Image or metadata differs from the synthesized map.', key)
    return images


def texture_records(spec, maps, name, *, folder='', created_at=None, attribution=None, license_id=UNKNOWN,
                    license_source=None):
    """Return a validated texture3d record per map. Paths are `folder` plus the file name."""
    from lookdev_contracts import portable_path, validate_resource
    from rig_errors import RigError, decode_json, timestamp

    _check(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,99}', name), 'NAME',
           'Use 1 to 100 letters, digits, dots, underscores or hyphens, starting with a letter or digit.', 'name')
    created_at = timestamp() if created_at is None else created_at
    _check(isinstance(created_at, str) and re.fullmatch(r'\d{4}(-\d\d){2}T\d\d(:\d\d){2}Z', created_at, re.ASCII),
           'TIME', 'Expected a UTC time like 2026-01-31T12:00:00Z.', 'created_at')
    try:
        datetime.strptime(created_at, '%Y-%m-%dT%H:%M:%SZ')
    except ValueError:
        raise RigError('PROC_TEXTURE_TIME', 'Expected a valid UTC date and time.', stage='lookdev',
                       asset='created_at') from None
    if license_source is None:
        license_source = ('No license was stated for this texture set.' if license_id == UNKNOWN
                          else 'License supplied by the caller.')
    description = recipe_text(spec)
    digest = _recipe_digest(description)
    # Read dimensions from the same snapshot as the digest.
    spec = decode_json(description)
    provenance = dict(
        origin='procedural-fixture', tool=GENERATOR + ' ' + VERSION, created_at=created_at,
        # The recipe is the only source. Its text is the description, so the digest can be checked.
        source_hashes=[digest],
        attribution=_text('Generated by ' + GENERATOR if attribution is None else attribution, 4096, 'attribution'),
        license=dict(identifier=_text(license_id, 256, 'license'),
                     source=_text(license_source, 4096, 'license_source')))
    _check(isinstance(folder, str), 'PATH', 'Expected a relative folder.', 'folder')
    if folder:
        try:
            portable_path(folder)
        except RigError:
            raise RigError('PROC_TEXTURE_PATH', 'Expected a portable relative folder.', stage='lookdev',
                           asset='folder') from None
    records = {}
    for key, item in _checked_maps(maps).items():
        _check(item.recipe_sha256 == digest, 'RECIPE', 'Map was made with a different recipe.')
        kind = MAPS[key]
        path = (folder + '/' if folder else '') + key + '.png'
        _check(len(path) <= 4096, 'PATH', 'The folder and file name together exceed the path limit.', 'folder',
               expected=4096)
        records[key] = validate_resource(dict(
            schema_version=1, kind='texture3d', id=name + '-' + kind.role, version='1.0.0',
            description=description, dependencies=[], capabilities=[], validation_status='unvalidated',
            provenance=provenance, role=kind.role, encoding=kind.encoding,
            file=dict(path=path, bytes=len(item.png), sha256=item.png_sha256),
            width=spec['width'], height=spec['height'], channels=kind.channels, bit_depth=8,
            wrap='repeat', filter='mipmap',
            normal_orientation='opengl-positive-y' if key == 'normal' else 'not-applicable'))
    return records


def _publish_files(destination, files):
    """Keep the parent and private stage pinned from creation through exclusive rename."""
    from atomic_publish import pinned_directory_fd, private_stage_fd, rename_no_replace_at, windows_private_stage

    if os.name == 'nt':
        with windows_private_stage(destination.parent, prefix='.textures-') as stage:
            for name, data in files.items():
                with (stage.path / name).open('xb') as stream:
                    stream.write(data)
            stage.publish_to(destination)
        return

    with pinned_directory_fd(destination.parent) as parent, private_stage_fd(parent, prefix='.textures-') as stage:
        os.mkdir('set', dir_fd=stage)
        payload = os.open('set', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=stage)
        try:
            def opener(name, flags):
                return os.open(name, flags | os.O_NOFOLLOW, dir_fd=payload)

            for name, data in files.items():
                with open(name, 'xb', opener=opener) as stream:
                    stream.write(data)
        finally:
            os.close(payload)
        rename_no_replace_at(stage, 'set', parent, destination.name)


def _set_files(maps, records):
    """Check a snapshot of the exact bytes that will be published."""
    from lookdev_contracts import canonical_bytes
    from lookdev_textures import Limits, verify_texture_document
    from rig_errors import RigError, decode_json

    images = _checked_maps(maps)
    records = dict(records) if isinstance(records, Mapping) else {}
    _check(records.keys() == MAPS.keys(), 'SET', 'Expected one record for each of the six maps.')
    digest = images['base_color'].recipe_sha256
    # The shared decoder budgets 96 working bytes per pixel. Admit the full generator range.
    limits = Limits(pixels=MAX_SIZE ** 2, working_bytes=96 * MAX_SIZE ** 2)
    files = {}
    shared = None
    for name, kind in MAPS.items():
        item = images[name]
        _check(item.recipe_sha256 == digest, 'SET', 'All maps must come from the same recipe.')
        try:
            document = canonical_bytes(records[name])
            record = decode_json(document)
            image_format = verify_texture_document(record, item.png, limits=limits).format
        except (TypeError, ValueError, OverflowError):
            # Schema and serialization errors can quote private paths or other supplied values.
            raise RigError('PROC_TEXTURE_RECORD', 'Invalid texture record or image.',
                           stage='lookdev', asset=name) from None
        provenance = record['provenance']
        _check(_recipe_digest(record.get('description', '')) == digest
               and provenance['source_hashes'] == [digest] and provenance['origin'] == 'procedural-fixture'
               and provenance['tool'] == GENERATOR + ' ' + VERSION and not record['dependencies'], 'RECORD',
               'Record does not match the recipe used to make the maps.', name)
        folder, _, filename = record['file']['path'].rpartition('/')
        suffix = '-' + kind.role
        _check(image_format == 'PNG' and filename == name + '.png' and record['id'].endswith(suffix)
               and (record['role'], record['encoding'], record['channels']) == kind
               and record['bit_depth'] == 8 and record['wrap'] == 'repeat' and record['filter'] == 'mipmap',
               'RECORD', 'Record does not match the map.', name)
        identity = (folder, record['id'].removesuffix(suffix), record['version'], provenance)
        if shared is None:
            shared = identity
        _check(identity == shared, 'RECORD', 'Records must share one folder, name, version and provenance.', name)
        files[name + '.png'] = item.png
        files[name + '.json'] = document
    return files


def _io_message(error):
    # Even strerror can contain a path supplied by an I/O adapter.
    if isinstance(error.errno, int) and error.errno in errno.errorcode:
        return os.strerror(error.errno)
    return 'File access failed.'


def write_set(destination, maps, records):
    """Publish all maps and records as one new folder; an existing path is never replaced."""
    from rig_errors import RigError

    try:
        destination = Path(destination)
        _check(destination.name not in ('', '..') and '\0' not in str(destination), 'OUTPUT',
               'Choose a name for the new folder.', 'output')
        _check(destination.parent.is_dir(), 'OUTPUT',
               'The folder that will hold the new folder does not exist.', 'output')
        _check(not os.path.lexists(destination), 'EXISTS', 'The output already exists; choose a new folder.', 'output')
        _publish_files(destination, _set_files(maps, records))
    except RigError:
        raise
    except (TypeError, ValueError):
        raise RigError('PROC_TEXTURE_OUTPUT', 'Invalid output location.', stage='lookdev',
                       asset='output') from None
    except OSError as exc:
        raise RigError('PROC_TEXTURE_IO', _io_message(exc), stage='lookdev', asset='output') from None


# Six output maps are admitted together, before constructing any pixel arrays.
MAX_TOTAL_PIXELS = 6 * 2048 * 2048
KINDS = ('brushed_metal', 'woven_fabric')


def generate_texture_set(kind, *, width=512, height=512, seed=0):
    """Generate periodic maps at 8-bit precision; dimensions include duplicated edges.

    Dimensions are 16..4096; the six maps together may contain at most
    MAX_TOTAL_PIXELS pixels. Seed is an unsigned 64-bit integer.

    Return maps (name to PNG bytes), documents (name to Texture3D document)
    and recipe in a dictionary. The epoch marks a fixture. Supply actual
    creation time, attribution and license before publication.
    PNG reproducibility assumes the same Pillow and zlib builds.
    Derivatives use unique samples with OpenGL positive V up.
    """
    if kind not in KINDS or not isinstance(kind, str):
        raise ValueError('unsupported texture recipe')
    if (type(width) is not int or type(height) is not int or
            not 16 <= width <= 4096 or not 16 <= height <= 4096 or
            6 * width * height > MAX_TOTAL_PIXELS):
        raise ValueError('texture dimensions exceed the pixel budget')
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError('seed must be an unsigned 64-bit integer')

    import numpy as np
    from PIL import Image

    def _png(array):
        stream = io.BytesIO()
        Image.fromarray(array).save(stream, format='PNG', compress_level=9)
        return stream.getvalue()

    def _edge(array):
        """Append periodic boundary samples without differentiating duplicated edges."""
        return np.concatenate((np.concatenate((array, array[:, :1]), axis=1),
                               np.concatenate((array[:1], array[:1, :1]), axis=1)), axis=0)

    def _quantize(array):
        return np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)

    rng = np.random.default_rng(seed)
    x = np.arange(width - 1, dtype=np.float64)[None, :] * (2 * np.pi / (width - 1))
    y = np.arange(height - 1, dtype=np.float64)[:, None] * (2 * np.pi / (height - 1))
    phases = rng.uniform(0, 2 * np.pi, 12)
    if kind == 'brushed_metal':
        # Mostly horizontal scratches, with weak variations along their length.
        field = (0.5 + 0.13 * np.sin(7*y + phases[0] + 0.22*np.sin(2*x + phases[1]))
                 + 0.08*np.sin(13*y + phases[2]) + 0.035*np.sin(3*x + 5*y + phases[3]))
        rough = 0.26 + 0.35 * field
        rgb = np.stack((0.43 + 0.31*field, 0.46 + 0.30*field, 0.50 + 0.28*field), axis=-1)
        metal = 1.0
    else:
        # Alternating warp/weft crowns and crossing relief, with seeded variation.
        warp = np.cos(8*x + phases[0])
        weft = np.cos(8*y + phases[1])
        field = (0.5 + 0.12*warp + 0.12*weft
                 + 0.10*warp*weft + 0.035*np.sin(3*x + 2*y + phases[2]))
        rough = 0.66 + 0.25*field
        rgb = np.stack((0.20 + 0.44*field, 0.11 + 0.31*field, 0.07 + 0.23*field), axis=-1)
        metal = 0.0

    # Central periodic derivatives in the unique domain. Top-down image rows
    # reverse the V axis, hence the positive row derivative in the green channel.
    # Scale for each axis's sample spacing, preserving the gain at 65 samples.
    dx = (np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)) * (0.5 * (width - 1) / 64)
    dy = (np.roll(field, -1, axis=0) - np.roll(field, 1, axis=0)) * (0.5 * (height - 1) / 64)
    normal = np.stack((-2*dx, 2*dy, np.ones_like(field)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    # Match the previous gain at 65 samples per axis, while measuring each
    # second derivative in the same periodic coordinate system.
    reference_step = 2 * np.pi / 64
    step_x = 2 * np.pi / (width - 1)
    step_y = 2 * np.pi / (height - 1)
    curvature_x = (np.roll(field, 1, 1) + np.roll(field, -1, 1) - 2*field) / step_x**2
    curvature_y = (np.roll(field, 1, 0) + np.roll(field, -1, 0) - 2*field) / step_y**2
    laplacian = (curvature_x + curvature_y) * reference_step**2
    ao = 1 - np.clip(2 * laplacian, 0, 0.55)
    rgba = np.concatenate((_quantize(rgb), np.full((*field.shape, 1), 255, dtype=np.uint8)), axis=-1)
    arrays = {'base_color': rgba, 'height': _quantize(field),
              'normal': _quantize(normal * 0.5 + 0.5),
              'metallic': np.full(field.shape, round(255*metal), dtype=np.uint8),
              'roughness': _quantize(rough), 'ao': _quantize(ao)}
    maps = {name: _png(_edge(array)) for name, array in arrays.items()}
    documents = {}
    for name, payload in maps.items():
        resource_id = f'{kind}-{name}-{seed}-{width}x{height}'
        role = {'base_color': 'base-color', 'ao': 'occlusion'}.get(name, name)
        documents[name] = {
            'schema_version': 1, 'id': resource_id, 'version': '1.0.0',
            'kind': 'texture3d', 'dependencies': [], 'capabilities': [],
            'provenance': {'origin': 'procedural-fixture', 'tool': 'lookdev_procedural_textures',
                           'created_at': '1970-01-01T00:00:00Z', 'source_hashes': [],
                           'attribution': 'Procedural fixture',
                           'license': {'identifier': 'unspecified', 'source': 'Owner determination required'}},
            'validation_status': 'unvalidated',
            'file': {'path': f'{resource_id}.png', 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload)},
            'role': role, 'encoding': 'srgb' if name == 'base_color' else 'data',
            'width': width, 'height': height,
            'channels': 4 if name == 'base_color' else 3 if name == 'normal' else 1,
            'bit_depth': 8, 'wrap': 'repeat', 'filter': 'linear',
            'normal_orientation': 'opengl-positive-y' if name == 'normal' else 'not-applicable',
        }
    return {'maps': maps, 'documents': documents,
            'recipe': {'kind': kind, 'seed': seed, 'width': width, 'height': height}}


def patterns():
    """Describe every pattern and its parameters, without loading an image library."""
    return dict(ok=True, generator=GENERATOR, version=VERSION, size=[MIN_SIZE, MAX_SIZE], maps=list(MAPS), patterns={
        name: dict(item._asdict(), parameters={key: value._asdict() for key, value in item.parameters.items()})
        for name, item in PATTERNS.items()})


def _generate(args):
    given = {}
    for item in args.parameter:
        name, separator, text = item.partition('=')
        try:
            given[name], repeated = float(text), name in given
        except ValueError:
            separator = ''
        _check(separator and not repeated, 'ARGUMENT', 'Expected --parameter NAME=NUMBER, once per name.', 'parameter')
    colors = {}
    for name in ('color_low', 'color_high'):
        if (text := getattr(args, name)) is not None:
            try:
                colors[name] = [float(part) for part in text.split(',')]
            except ValueError:
                colors[name] = None
            _check(colors[name] is not None, 'COLOR', 'Expected three linear-sRGB values like 0.5,0.4,0.3.', name)
    spec, maps = synthesize(args.pattern, width=args.width, height=args.height, seed=args.seed,
                            tile_size_meters=args.tile_size_meters, parameters=given, **colors)
    provided = {name: value for name, value in (('attribution', args.attribution), ('license_id', args.license),
                                                ('license_source', args.license_source)) if value is not None}
    records = texture_records(spec, maps, args.name, created_at=args.created_at, **provided)
    write_set(args.output, maps, records)
    return dict(ok=True, recipe=spec, maps={name: dict(
        file=records[name]['file'], record=name + '.json', pixels_sha256=item.pixels_sha256,
        edge_delta=item.edge_delta) for name, item in maps.items()}, network_calls=False)


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        from rig_errors import RigError

        # argparse's message can quote user-supplied option names and values.
        raise RigError('PROC_TEXTURE_ARGUMENT', 'Invalid command or option. Use --help for usage.',
                       stage='lookdev') from None


def main(argv=None):
    from rig_errors import RigError

    parser = _ArgumentParser(description='Write seamless procedural PBR texture sets.')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('patterns', help='List the patterns, their parameters and their defaults.')
    make = commands.add_parser('generate', help='Write six maps and their texture3d records to a new folder.')
    make.add_argument('--pattern', required=True, help='One of: ' + ', '.join(PATTERNS))
    make.add_argument('--output', required=True, help='Folder to create. It must not exist yet.')
    make.add_argument('--name', required=True, help='Start of every record ID.')
    make.add_argument('--width', type=int, default=512)
    make.add_argument('--height', type=int, default=512)
    make.add_argument('--seed', type=int, default=0)
    make.add_argument('--tile-size-meters', type=float, help='Real width of one texture repeat.')
    make.add_argument('--parameter', action='append', default=[], metavar='NAME=NUMBER')
    make.add_argument('--color-low', metavar='R,G,B', help='Linear-sRGB color where the tone is 0.')
    make.add_argument('--color-high', metavar='R,G,B', help='Linear-sRGB color where the tone is 1.')
    make.add_argument('--created-at', help='UTC time for the records (YYYY-MM-DDTHH:MM:SSZ); default is now.')
    make.add_argument('--attribution')
    make.add_argument('--license', help='License identifier for the records; default is ' + UNKNOWN + '.')
    make.add_argument('--license-source')
    try:
        args = parser.parse_args(argv)
        print(json.dumps(patterns() if args.command == 'patterns' else _generate(args), indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    except OSError as exc:
        # The full text of an OSError holds the local path.
        message = _io_message(exc)
        print(json.dumps(dict(ok=False, error=dict(code='PROC_TEXTURE_IO', message=message)), indent=2),
              file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
