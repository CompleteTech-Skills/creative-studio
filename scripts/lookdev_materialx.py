"""Translate LookDev material3d records to and from MaterialX (.mtlx) documents.

Supported shaders are standard_surface and open_pbr_surface. No shader is compiled
or rendered. Values that MaterialX cannot state stay in one attribute that other
tools ignore, and every such value is reported.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from xml.parsers import expat

from lookdev_contracts import MAX_RESOURCE_BYTES, canonical_bytes, definitions, portable_path, validate_resource
from rig_errors import RigError, atomic_bytes, decode_json, open_payload, require, timestamp

VERSION = '1.0.0'
MODELS = ('standard_surface', 'open_pbr_surface')
MTLX_VERSIONS = ('1.38', '1.39')
MAX_DOCUMENT_BYTES = 8 * 1024 * 1024
MAX_IMAGE_BYTES = 64 * 1024 * 1024
MAX_ELEMENTS = 20_000
MAX_DEPTH = 32
MAX_ATTRIBUTES = 64
MAX_NODE_VISITS = 10_000
METADATA = 'hatch_material3d'
UNKNOWN = 'NOASSERTION'

# Contract value -> shader input, for each shader.
INPUTS = {
    'standard_surface': dict(
        weight='base', base_color='base_color', metallic='metalness', roughness='specular_roughness',
        ior='specular_IOR', specular='specular', specular_color='specular_color', transmission='transmission',
        depth='transmission_depth', depth_color='transmission_color', subsurface='subsurface',
        subsurface_color='subsurface_color', radius='subsurface_scale', radius_scale='subsurface_radius',
        emission='emission', emission_color='emission_color', clearcoat='coat', clearcoat_roughness='coat_roughness',
        clearcoat_normal='coat_normal', sheen='sheen', sheen_color='sheen_color', sheen_roughness='sheen_roughness',
        anisotropy='specular_anisotropy', turn='specular_rotation', film='thin_film_thickness',
        film_ior='thin_film_IOR', opacity='opacity', normal='normal'),
    'open_pbr_surface': dict(
        weight='base_weight', base_color='base_color', metallic='base_metalness', roughness='specular_roughness',
        ior='specular_ior', specular='specular_weight', specular_color='specular_color',
        transmission='transmission_weight', depth='transmission_depth', depth_color='transmission_color',
        subsurface='subsurface_weight', subsurface_color='subsurface_color', radius='subsurface_radius',
        radius_scale='subsurface_radius_scale', emission='emission_luminance', emission_color='emission_color',
        clearcoat='coat_weight', clearcoat_roughness='coat_roughness', clearcoat_normal='geometry_coat_normal',
        sheen='fuzz_weight', sheen_color='fuzz_color', sheen_roughness='fuzz_roughness',
        anisotropy='specular_roughness_anisotropy', turn='geometry_tangent', film='thin_film_thickness',
        film_ior='thin_film_ior', film_weight='thin_film_weight', opacity='geometry_opacity', normal='geometry_normal')}
COLORS = {'base_color', 'specular_color', 'depth_color', 'subsurface_color', 'radius_scale', 'emission_color', 'sheen_color'}
# What a shader uses when a document leaves an input out.
DEFAULTS = {
    'standard_surface': dict(
        weight=1., base_color=(.8,) * 3, metallic=0., roughness=.2, ior=1.5, specular=1., specular_color=(1.,) * 3,
        transmission=0., depth=0., depth_color=(1.,) * 3, subsurface=0., subsurface_color=(1.,) * 3, radius=1.,
        radius_scale=(1.,) * 3, emission=0., emission_color=(1.,) * 3, clearcoat=0., clearcoat_roughness=.1,
        sheen=0., sheen_color=(1.,) * 3, sheen_roughness=.3, anisotropy=0., film=0., film_ior=1.5),
    'open_pbr_surface': dict(
        weight=1., base_color=(.8,) * 3, metallic=0., roughness=.3, ior=1.5, specular=1., specular_color=(1.,) * 3,
        transmission=0., depth=0., depth_color=(1.,) * 3, subsurface=0., subsurface_color=(.8,) * 3, radius=1.,
        radius_scale=(1., .5, .25), emission=0., emission_color=(1.,) * 3, clearcoat=0., clearcoat_roughness=0.,
        sheen=0., sheen_color=(1.,) * 3, sheen_roughness=.5, anisotropy=0., film=.5, film_ior=1.4, film_weight=0.)}
# Shader inputs without a contract value: input -> (value that changes nothing, shader default, weight it depends on).
UNMAPPED = {
    'standard_surface': dict(
        diffuse_roughness=(0., 0., None), transmission_scatter=((0.,) * 3, (0.,) * 3, 'transmission'),
        transmission_scatter_anisotropy=(0., 0., 'transmission'), transmission_dispersion=(0., 0., 'transmission'),
        transmission_extra_roughness=(0., 0., 'transmission'), subsurface_anisotropy=(0., 0., 'subsurface'),
        coat_color=((1.,) * 3, (1.,) * 3, 'clearcoat'), coat_anisotropy=(0., 0., 'clearcoat'),
        coat_rotation=(0., 0., 'clearcoat'), coat_IOR=(1.5, 1.5, 'clearcoat'), coat_affect_color=(0., 0., 'clearcoat'),
        coat_affect_roughness=(0., 0., 'clearcoat'), thin_walled=(False, False, None), tangent=(None, None, None)),
    'open_pbr_surface': dict(
        base_diffuse_roughness=(0., 0., None), transmission_scatter=((0.,) * 3, (0.,) * 3, 'transmission'),
        transmission_scatter_anisotropy=(0., 0., 'transmission'), transmission_dispersion_scale=(0., 0., 'transmission'),
        transmission_dispersion_abbe_number=(20., 20., 'transmission'),
        subsurface_scatter_anisotropy=(0., 0., 'subsurface'), coat_color=((1.,) * 3, (1.,) * 3, 'clearcoat'),
        coat_roughness_anisotropy=(0., 0., 'clearcoat'), coat_ior=(1.5, 1.6, 'clearcoat'),
        coat_darkening=(0., 1., 'clearcoat'), geometry_thin_walled=(False, False, None),
        geometry_coat_tangent=(None, None, 'clearcoat'))}
# The contract's coat is the glTF one: index 1.5, and no darkening of the layers below.
COAT = {'standard_surface': {}, 'open_pbr_surface': dict(coat_ior=1.5, coat_darkening=0.)}
# Values that are translated, compared and kept together: name -> (surface fields, texture slots).
UNITS = dict(
    base_color=(('base_color', 'opacity', 'alpha_mode', 'alpha_cutoff'), ('base_color', 'opacity')),
    metallic=(('metallic',), ('metallic',)), roughness=(('roughness',), ('roughness',)), ior=(('ior',), ()),
    specular=(('specular',), ()), transmission=(('transmission',), ('transmission',)),
    volume=(('volume',), ('thickness',)), subsurface=(('subsurface',), ()), emission=(('emission',), ('emission',)),
    clearcoat=(('clearcoat',), ('clearcoat', 'clearcoat_roughness')), sheen=(('sheen',), ('sheen_color', 'sheen_roughness')),
    anisotropy=(('anisotropy',), ('anisotropy',)), iridescence=(('iridescence',), ('iridescence',)),
    normal=(('normal',), ('normal',)), height=(('height',), ('height',)),
    displacement=(('displacement',), ('displacement',)), occlusion=(('occlusion',), ('occlusion',)),
    double_sided=(('double_sided',), ()))
COLOR_SLOTS = {'base_color', 'emission', 'sheen_color'}
WRAPS = {'repeat': 'periodic', 'clamp': 'clamp', 'mirror': 'mirror'}
FILTERS = {'nearest': 'closest', 'linear': 'linear', 'mipmap': 'linear'}
CHANNELS = {'float': 'r', 'vector2': 'rg', 'color3': 'rgb', 'vector3': 'rgb', 'color4': 'rgba', 'vector4': 'rgba'}
SIZES = {'float': 1, 'integer': 1, 'vector2': 2, 'color3': 3, 'vector3': 3, 'color4': 4, 'vector4': 4}
IDENTITY = (1., 0., 0., 1., 0., 0.)
NUMBER = re.compile(r'[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?', re.ASCII)
# Errors from the shared readers can quote keys or paths of the document, so only these fixed texts are shown.
MESSAGES = {'LOOKDEV_SCHEMA': 'A field is missing, unknown or outside its range.',
            'LOOKDEV_PATH': 'Paths must be portable, relative and inside the project folder.',
            'LOOKDEV_ALPHA': 'OPAQUE needs full opacity; use MASK or BLEND.',
            'LOOKDEV_DIRECTION': 'The anisotropy direction must have unit length.',
            'LOOKDEV_RANGE': 'The film thickness interval is reversed.',
            'LOOKDEV_LIMIT': 'The document is too large.',
            'LOOKDEV_POLICY': 'A strict render policy forbids approximations and fallback.',
            'LOOKDEV_DEPENDENCY': 'Every reference must be listed in dependencies.',
            'LOOKDEV_TEXTURE_CONFLICT': 'Use either an embedded map or its texture slot, not both.',
            'RIG_JSON': 'The file is not valid JSON.', 'RIG_JSON_DUPLICATE': 'A JSON key appears twice.',
            'RIG_JSON_DEPTH': 'JSON nesting is too deep.', 'RIG_NONFINITE': 'Numbers must be finite.',
            'RIG_LIMIT_JSON': 'The document is too large.'}


class _Unsupported(Exception):
    """A document uses something that has no contract equivalent; the text is safe to show."""


def _check(condition, code, message, asset=None, **details):
    require(condition, 'LOOKDEV_MTLX_' + code, message, asset=asset, stage='lookdev-materialx', **details)


@lru_cache(maxsize=1)
def _field_names():
    names = set()

    def walk(value):
        if isinstance(value, dict):
            names.update(value.get('properties', {}))
            value = list(value.values())
        if isinstance(value, list):
            for child in value:
                walk(child)
    walk(definitions())
    return names


def _contract(operation, *arguments, **options):
    """Run a shared reader or validator, and keep document text out of its error."""
    try:
        return operation(*arguments, **options)
    except RigError as exc:
        code = exc.report['code']
        missing = isinstance(exc.__cause__, ImportError)
        message = ('Install requirements-rig.txt for contract validation.' if missing else
                   MESSAGES.get(code, 'The document does not meet the look-development contract.'))
        asset = exc.report['asset'] if code == 'LOOKDEV_SCHEMA' else None
        if asset:
            asset = '.'.join(part if part in _field_names() or part.isdecimal() else '*' for part in asset.split('.'))
        raise RigError(code, message, stage='lookdev-materialx', asset=asset) from None


# --- Values shared by both directions ---------------------------------------------------------

@dataclass(frozen=True)
class Sample:
    """One read of an image. The placement is a 2x2 matrix and offset in MaterialX UV space."""
    path: str
    channels: str
    encoding: str
    wrap: str
    filter: str
    texcoord: int = 0
    placement: tuple = IDENTITY


@dataclass(frozen=True)
class Product:
    """A constant (one or three numbers) times zero or more image reads."""
    coefficient: tuple
    samples: tuple = ()


@dataclass(frozen=True)
class Mask:
    """1 where the coverage reaches the cutoff, else 0."""
    coverage: Product
    cutoff: float


@dataclass(frozen=True)
class Normal:
    sample: Sample
    scale: float


@dataclass(frozen=True)
class Turn:
    """Rotation of the tangent as a fraction of a full turn."""
    turns: float


def _close(first, second, relative=1e-9, absolute=1e-12):
    return math.isclose(first, second, rel_tol=relative, abs_tol=absolute)


def _same(first, second):
    """Compare two shader values, allowing the six digits that MaterialX libraries write."""
    def close(a, b):
        return len(a) == len(b) and all(_close(x, y, 1e-5, 1e-6) for x, y in zip(a, b))

    def same_sample(a, b):
        return replace(a, placement=IDENTITY) == replace(b, placement=IDENTITY) and close(a.placement, b.placement)
    if type(first) is not type(second):
        return False
    if isinstance(first, Product):
        order = lambda item: (item.path, item.channels, item.texcoord, item.placement)
        return (close(first.coefficient, second.coefficient) and len(first.samples) == len(second.samples)
                and all(map(same_sample, sorted(first.samples, key=order), sorted(second.samples, key=order))))
    if isinstance(first, Mask):
        return close((first.cutoff,), (second.cutoff,)) and _same(first.coverage, second.coverage)
    if isinstance(first, Normal):
        return close((first.scale,), (second.scale,)) and same_sample(first.sample, second.sample)
    difference = abs(first.turns - second.turns) % 1
    return min(difference, 1 - difference) <= 2e-6


def _same_inputs(first, second):
    return set(first) == set(second) and all(_same(value, second[name]) for name, value in first.items())


def _placement(slot):
    """UV transform of a slot (scale, rotate, translate, V down as in glTF) for MaterialX (V up)."""
    angle, (sx, sy), (tx, ty) = slot['rotation_radians'], slot['scale'][:2], slot['offset'][:2]
    c, s = math.cos(angle), math.sin(angle)
    return tuple(map(float, (c * sx, s * sy, -s * sx, c * sy, tx - s * sy, 1 - ty - c * sy)))


def _slot_transform(placement):
    a, b, c, d, x, y = placement
    angle = math.atan2(-c, a) if a or c else math.atan2(b, d)
    cosine, sine = math.cos(angle), math.sin(angle)
    sx, sy = cosine * a - sine * c, cosine * d + sine * b
    if not (_close(b, sine * sy, 1e-6, 1e-6 * max(1, abs(sy))) and _close(d, cosine * sy, 1e-6, 1e-6 * max(1, abs(sy)))):
        raise _Unsupported('The texture placement is sheared.')
    return dict(scale=[sx, sy, 1.], offset=[x + sine * sy, 1 - y - cosine * sy, 0.], rotation_radians=angle)


class Textures:
    """Verified texture3d records of one material, looked up by reference or by image."""

    def __init__(self):
        self.records = {}

    def load(self, reference, read, *, images=True):
        """Read and verify one referenced record, and its image unless images is false."""
        payload = read(reference['path'], MAX_RESOURCE_BYTES)
        _check(hashlib.sha256(payload).hexdigest() == reference['sha256'], 'HASH',
               'A texture record does not match its reference.')
        record = _contract(validate_resource, _contract(decode_json, payload))
        _check(record['kind'] == 'texture3d' == reference['kind'] and
               (record['id'], record['version']) == (reference['id'], reference['version']), 'REFERENCE',
               'A texture reference names another resource.')
        if images:
            image = read(record['file']['path'], MAX_IMAGE_BYTES)
            _check((len(image), hashlib.sha256(image).hexdigest()) == (record['file']['bytes'], record['file']['sha256']),
                   'HASH', 'An image does not match its texture record.')
        self.add(reference, record)

    def add(self, reference, record):
        self.records[canonical_bytes(reference)] = reference, record

    def __getitem__(self, reference):
        return self.records[canonical_bytes(reference)][1]

    def __contains__(self, reference):
        return canonical_bytes(reference) in self.records

    def find(self, sample, role):
        color = role in ('base-color', 'emission', 'sheen-color')
        for reference, record in self.records.values():
            if (record['role'] == role and record['file']['path'] == sample.path
                    and record['wrap'] == sample.wrap and FILTERS[record['filter']] == FILTERS[sample.filter]
                    and (not color or record['encoding'] == sample.encoding)):
                return deepcopy(reference)
        return None


def _role(slot):
    return 'normal' if slot == 'clearcoat_normal' else slot.replace('_', '-')


def _shader_values(surface, slots, textures, model):
    """Every shader input that states a value of this surface, by contract name."""
    values = {}

    def sample(slot, channels=None):
        record = textures[slot['texture']]
        channels = channels or slot['channels']
        return Sample(record['file']['path'], channels, record['encoding'] if channels == 'rgb' else 'data',
                      record['wrap'], 'linear' if record['filter'] == 'mipmap' else record['filter'],
                      slot['texcoord'], _placement(slot))

    def product(factor, name):
        factor = tuple(map(float, factor if isinstance(factor, (list, tuple)) else (factor,)))
        if name not in slots:
            return Product(factor)
        slot = slots[name]
        return Product(tuple(value * slot['strength'] for value in factor),
                       (sample(slot, 'rgb' if name in COLOR_SLOTS else None),))

    def embedded(item):
        reference = dict(texture=item['texture'], channels='rgb', texcoord=0, scale=[1, 1, 1], offset=[0, 0, 0],
                         rotation_radians=0)
        return Normal(replace(sample(reference), encoding='data'), float(item['strength']))
    values.update(base_color=product(surface['base_color'][:3], 'base_color'),
                  metallic=product(surface['metallic'], 'metallic'), roughness=product(surface['roughness'], 'roughness'),
                  ior=product(surface['ior'], None))
    if surface['alpha_mode'] != 'OPAQUE':
        coverage = product(surface['base_color'][3] * surface['opacity'], 'opacity')
        if slots.get('base_color', {}).get('channels') == 'rgba':
            coverage = replace(coverage, samples=(sample(slots['base_color'], 'a'), *coverage.samples))
        if surface['alpha_mode'] == 'MASK':
            values['opacity'] = Mask(coverage, float(surface['alpha_cutoff']))
        elif coverage != Product((1.,)):  # Full coverage is what the shader does without the input.
            values['opacity'] = coverage
    if 'specular' in surface:
        values.update(specular=product(surface['specular']['strength'], None),
                      specular_color=product(surface['specular']['color'], None))
    if 'transmission' in surface or 'transmission' in slots:
        values['transmission'] = product(surface.get('transmission', 1), 'transmission')
    if 'volume' in surface:
        values.update(depth=product(surface['volume']['attenuation_distance_meters'], None),
                      depth_color=product(surface['volume']['attenuation_color'], None))
    if 'subsurface' in surface:
        item = surface['subsurface']
        # OpenPBR limits the radius color to one, so the largest radius becomes the common length.
        length = (max(item['radius_meters']) or 1.) if model == 'open_pbr_surface' else 1.
        values.update(subsurface=product(item['weight'], None), subsurface_color=product(item['color'], None),
                      radius=product(length, None), radius_scale=product([x / length for x in item['radius_meters']], None))
    if 'emission' in surface or 'emission' in slots:
        item = surface.get('emission', dict(color=[1, 1, 1], strength_watts_per_square_meter=1))
        values.update(emission=product(item['strength_watts_per_square_meter'], None),
                      emission_color=product(item['color'], 'emission'))
    # A slot multiplies its surface value, as in glTF. Without a surface value it stands alone.
    if {'clearcoat', 'clearcoat_roughness'} & {*surface, *slots}:
        item = surface.get('clearcoat', {})
        values.update(clearcoat=product(item.get('weight', float('clearcoat' in slots)), 'clearcoat'),
                      clearcoat_roughness=product(item.get('roughness', float('clearcoat_roughness' in slots)),
                                                  'clearcoat_roughness'))
        if 'normal' in item:
            values['clearcoat_normal'] = embedded(item['normal'])
    if {'sheen', 'sheen_color', 'sheen_roughness'} & {*surface, *slots}:
        item = surface.get('sheen', dict(weight=1, color=[1, 1, 1], roughness=1))
        values.update(sheen=product(item['weight'], None), sheen_color=product(item['color'], 'sheen_color'),
                      sheen_roughness=product(item['roughness'], 'sheen_roughness'))
    if 'anisotropy' in surface or 'anisotropy' in slots:
        item = surface.get('anisotropy', dict(strength=1, direction=[1, 0], rotation_radians=0))
        turns = (item['rotation_radians'] + math.atan2(item['direction'][1], item['direction'][0])) / math.tau % 1
        values.update(anisotropy=product(item['strength'], 'anisotropy'), turn=Turn(turns))
    if 'iridescence' in surface:
        item, thickness = surface['iridescence'], surface['iridescence']['thickness_max_nanometers']
        if model == 'open_pbr_surface':
            values.update(film_weight=product(item['weight'], 'iridescence'), film=product(thickness / 1000, None))
        else:
            values['film'] = product(thickness if item['weight'] else 0, None)
        values['film_ior'] = product(item['ior'], None)
    if 'normal' in slots:
        values['normal'] = Normal(sample(slots['normal']), float(slots['normal']['strength']))
    elif 'normal' in surface:
        values['normal'] = embedded(surface['normal'])
    return values


def _surface(values, model, bind):
    """Contract surface and slots that these shader inputs state; bind(sample, slot) gives a texture reference."""
    surface, slots = {}, {}

    def value(name):
        if name in values:
            return values[name]
        default = DEFAULTS[model][name]
        return Product(default if isinstance(default, tuple) else (default,))

    def slot(name, sample, strength):
        slots[name] = dict(texture=bind(sample, name), texcoord=sample.texcoord, channels=sample.channels,
                           **_slot_transform(sample.placement), strength=strength)

    def color(name, slot_name=None):
        item = value(name)
        if not item.samples:
            return list(item.coefficient)
        strength = max(1., *item.coefficient)
        slot(slot_name, item.samples[0], strength)
        return [x / strength for x in item.coefficient]

    def scalar(name, slot_name=None):
        item = value(name)
        if not item.samples:
            return item.coefficient[0]
        strength = max(1., item.coefficient[0])
        slot(slot_name, item.samples[0], strength)
        return item.coefficient[0] / strength

    def embedded(item):
        return dict(texture=bind(item.sample, 'clearcoat_normal'), strength=item.scale, orientation='opengl-positive-y')
    surface.update(base_color=[*color('base_color', 'base_color'), 1.], base_color_space='linear-srgb',
                   metallic=scalar('metallic', 'metallic'), roughness=scalar('roughness', 'roughness'), ior=scalar('ior'),
                   opacity=1., alpha_mode='OPAQUE', alpha_cutoff=.5, double_sided=False,
                   normal_orientation='opengl-positive-y')
    if 'opacity' in values:
        item = values['opacity']
        coverage = item.coverage if isinstance(item, Mask) else item
        base = value('base_color').samples
        rest = list(coverage.samples)
        for sample in coverage.samples:
            if base and sample.channels == 'a' and _is_alpha_of(sample, base[0]):
                slots['base_color']['channels'] = 'rgba'
                rest.remove(sample)
                break
        strength = 1.
        if rest:
            strength = max(1., coverage.coefficient[0])
            slot('opacity', rest[0], strength)
        surface['opacity'] = coverage.coefficient[0] / strength
        if isinstance(item, Mask):
            surface.update(alpha_mode='MASK', alpha_cutoff=item.cutoff)
        elif coverage.samples or coverage.coefficient[0] != 1:
            surface['alpha_mode'] = 'BLEND'
    if {'specular', 'specular_color'} & set(values):
        surface['specular'] = dict(strength=scalar('specular'), color=color('specular_color'))
    if 'transmission' in values:
        surface['transmission'] = scalar('transmission', 'transmission')
    if value('depth').coefficient[0]:
        surface['volume'] = dict(thickness_meters=0., attenuation_distance_meters=scalar('depth'),
                                 attenuation_color=color('depth_color'))
    if {'subsurface', 'subsurface_color', 'radius', 'radius_scale'} & set(values):
        length = scalar('radius')
        surface['subsurface'] = dict(weight=scalar('subsurface'), radius_meters=[x * length for x in color('radius_scale')],
                                     color=color('subsurface_color'), method='random-walk')
    if {'emission', 'emission_color'} & set(values):
        tint, strength = color('emission_color', 'emission'), scalar('emission')
        brightest = max(1., *tint)
        surface['emission'] = dict(color=[x / brightest for x in tint], strength_watts_per_square_meter=strength * brightest)
    if {'clearcoat', 'clearcoat_roughness', 'clearcoat_normal'} & set(values):
        surface['clearcoat'] = dict(weight=scalar('clearcoat', 'clearcoat'),
                                    roughness=scalar('clearcoat_roughness', 'clearcoat_roughness'))
        if 'clearcoat_normal' in values:
            surface['clearcoat']['normal'] = embedded(values['clearcoat_normal'])
    if {'sheen', 'sheen_color', 'sheen_roughness'} & set(values):
        surface['sheen'] = dict(weight=scalar('sheen'), color=color('sheen_color', 'sheen_color'),
                                roughness=scalar('sheen_roughness', 'sheen_roughness'))
    if {'anisotropy', 'turn'} & set(values):
        surface['anisotropy'] = dict(strength=scalar('anisotropy', 'anisotropy'), direction=[1., 0.],
                                     rotation_radians=values['turn'].turns * math.tau if 'turn' in values else 0.)
    if {'film', 'film_ior', 'film_weight'} & set(values):
        thickness = scalar('film')
        if model == 'open_pbr_surface':
            weight, thickness = scalar('film_weight', 'iridescence'), thickness * 1000
        else:
            weight = float(thickness > 0)
        surface['iridescence'] = dict(weight=weight, ior=scalar('film_ior'), thickness_min_nanometers=thickness,
                                      thickness_max_nanometers=thickness)
    if 'normal' in values:
        slot('normal', values['normal'].sample, values['normal'].scale)
    return surface, slots


def _is_alpha_of(sample, color):
    return _same(Product((1.,), (replace(sample, channels='rgb', encoding=color.encoding),)), Product((1.,), (color,)))


def _unit(surface, slots, name):
    fields, names = UNITS[name]
    return dict(surface={key: surface[key] for key in fields if key in surface},
                texture_slots={key: slots[key] for key in names if key in slots})


def _lost(original, visible, where=''):
    """Fields of a record that its translation does not give back."""
    if isinstance(original, dict) and isinstance(visible, dict):
        for key, child in original.items():
            yield from _lost(child, visible.get(key), where + '.' + key)
    elif isinstance(original, list) and isinstance(visible, list) and len(original) == len(visible):
        if any(list(_lost(*pair)) for pair in zip(original, visible)):
            yield where[1:]
    elif isinstance(original, (int, float)) and isinstance(visible, (int, float)):
        if not _close(original, visible):
            yield where[1:]
    elif original != visible:
        yield where[1:]


# --- Export -----------------------------------------------------------------------------------

def _text(value):
    for character, escaped in (('&', '&amp;'), ('<', '&lt;'), ('>', '&gt;'), ('"', '&quot;')):
        value = value.replace(character, escaped)
    return value


def _number(value):
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (tuple, list)):
        return ', '.join(map(_number, value))
    return repr(value + 0.) if isinstance(value, float) else str(value)


class _Writer:
    """Collects the nodegraph and the shader inputs that read from it."""

    def __init__(self, model, folder):
        self.model, self.folder, self.nodes, self.inputs = model, folder, [], []

    @staticmethod
    def element(tag, attributes, children=(), depth=1):
        text = '  ' * depth + '<' + tag + ''.join(' %s="%s"' % (key, _text(value)) for key, value in attributes)
        if not children:
            return [text + ' />']
        return [text + '>', *(line for child in children for line in child), '  ' * depth + '</' + tag + '>']

    def input(self, name, kind, source, depth=3, **extra):
        # A source is a node name, or a value.
        where = ('nodename', source) if isinstance(source, str) and kind not in ('string', 'filename') else \
                ('value', source if isinstance(source, str) else _number(source))
        return self.element('input', [('name', name), ('type', kind), where, *extra.items()], depth=depth)

    def node(self, tag, name, kind, *inputs):
        self.nodes += self.element(tag, [('name', name), ('type', kind)], inputs, depth=2)
        return name

    def file(self, path):
        prefix = self.folder + '/' if self.folder else ''
        _check(path.startswith(prefix), 'LAYOUT',
               'Write the document in the project folder or in a folder above all its images.')
        return path[len(prefix):]

    def image(self, name, sample):
        """Write the nodes for one image read and return the node that holds the requested channels."""
        extra = []
        if sample.texcoord or sample.placement != IDENTITY:
            a, b, c, d, x, y = sample.placement
            uv = self.node('texcoord', name + '_uv', 'vector2', self.input('index', 'integer', sample.texcoord))
            if sample.placement != IDENTITY:
                transform = _slot_transform(sample.placement)
                uv = self.node('multiply', name + '_scale', 'vector2', self.input('in1', 'vector2', uv),
                               self.input('in2', 'vector2', transform['scale'][:2]))
                uv = self.node('rotate2d', name + '_rotate', 'vector2', self.input('in', 'vector2', uv),
                               self.input('amount', 'float', math.degrees(transform['rotation_radians'])))
                uv = self.node('add', name + '_offset', 'vector2', self.input('in1', 'vector2', uv),
                               self.input('in2', 'vector2', (x, y)))
            extra = [self.input('texcoord', 'vector2', uv)]
        color = sample.encoding != 'data'
        kind = ('color3' if color else 'vector3') if len(sample.channels) == 3 else \
               {'r': 'float', 'g': 'vector3', 'b': 'vector3', 'a': 'vector4'}[sample.channels]
        space = dict(colorspace='srgb_texture' if sample.encoding == 'srgb' else 'lin_rec709') if color else {}
        self.node('image', name + '_image', kind, self.input('file', 'filename', self.file(sample.path), **space), *extra,
                  self.input('uaddressmode', 'string', WRAPS[sample.wrap]),
                  self.input('vaddressmode', 'string', WRAPS[sample.wrap]),
                  self.input('filtertype', 'string', FILTERS[sample.filter]))
        if sample.channels in ('r', 'rgb'):
            return name + '_image'
        return self.node('extract', name + '_channel', 'float', self.input('in', kind, name + '_image'),
                         self.input('index', 'integer', 'rgba'.index(sample.channels)))

    def product(self, name, value):
        """Return a node name, or plain numbers for a constant."""
        size = len(value.coefficient)
        kind, constant = ('float', value.coefficient[0]) if size == 1 else ('color3', value.coefficient)
        result = None
        for index, sample in enumerate(value.samples):
            image = self.image(name + (str(index + 1) if index else ''), sample)
            result = image if result is None else self.node(
                'multiply', name + '_product', kind, self.input('in1', kind, result), self.input('in2', kind, image))
        if result is None or any(x != 1 for x in value.coefficient):
            result = constant if result is None else self.node(
                'multiply', name + '_factor', kind, self.input('in1', kind, result), self.input('in2', kind, constant))
        return result

    def connect(self, name, kind, source):
        if isinstance(source, str):
            self.nodes += self.element('output', [('name', name), ('type', kind), ('nodename', source)], depth=2)
            where = [('nodegraph', None), ('output', name)]
        else:
            where = [('value', _number(source))]
        self.inputs.append([('name', name), ('type', kind), *where])

    def write(self, name, value):
        shader_input = INPUTS[self.model][name]
        if isinstance(value, Normal):
            image = self.image(name, value.sample)
            node = self.node('normalmap', name + '_map', 'vector3', self.input('in', 'vector3', image),
                             self.input('scale', 'float', value.scale))
            return self.connect(shader_input, 'vector3', node)
        if isinstance(value, Turn):
            if self.model == 'standard_surface':
                return self.connect(shader_input, 'float', value.turns)
            if not value.turns:
                return None
            tangent = self.node('tangent', 'turn_tangent', 'vector3', self.input('space', 'string', 'world'))
            normal = self.node('normal', 'turn_normal', 'vector3', self.input('space', 'string', 'world'))
            node = self.node('rotate3d', 'turn_rotate', 'vector3', self.input('in', 'vector3', tangent),
                             self.input('amount', 'float', value.turns * 360), self.input('axis', 'vector3', normal))
            return self.connect(shader_input, 'vector3', node)
        if name != 'opacity':
            return self.connect(shader_input, 'color3' if name in COLORS else 'float', self.product(name, value))
        source = self.product(name, value.coverage if isinstance(value, Mask) else value)
        if isinstance(value, Mask):
            source = self.node('ifgreatereq', 'opacity_mask', 'float', self.input('value1', 'float', source),
                               self.input('value2', 'float', value.cutoff), self.input('in1', 'float', 1.),
                               self.input('in2', 'float', 0.))
        if self.model == 'open_pbr_surface':
            return self.connect(shader_input, 'float', source)
        source = self.node('convert', 'opacity_color', 'color3', self.input('in', 'float', source)) \
            if isinstance(source, str) else (source,) * 3
        return self.connect(shader_input, 'color3', source)

    def document(self, version, name, metadata=None):
        lines = ['<?xml version="1.0"?>', '<materialx version="%s" colorspace="lin_rec709">' % version]
        lines += self.element('attributedef', [('name', 'AD_' + METADATA), ('attrname', METADATA), ('type', 'string'),
                                               ('value', ''), ('elements', 'surfacematerial')])
        if self.nodes:
            lines += self.element('nodegraph', [('name', 'NG_' + name)], [self.nodes])
        inputs = [self.element('input', [(key, 'NG_' + name if text is None else text) for key, text in item], depth=2)
                  for item in self.inputs]
        lines += self.element(self.model, [('name', 'SR_' + name), ('type', 'surfaceshader')], inputs)
        lines += self.element('surfacematerial', [('name', 'M_' + name), ('type', 'material'),
                                           *([(METADATA, metadata)] if metadata else [])], [
            self.element('input', [('name', 'surfaceshader'), ('type', 'surfaceshader'), ('nodename', 'SR_' + name)], depth=2)])
        return ('\n'.join([*lines, '</materialx>']) + '\n').encode('utf-8')


def _entry(field, status, reason):
    return dict(field=field, status=status, reason=reason)


def _active(surface, slots, name, weight):
    return name in slots or bool(surface.get(name, {}).get(weight))


def _notes(surface, slots, model):
    """Say where a translated value rests on an assumption or on a different shading model."""
    if _active(surface, slots, 'emission', 'strength_watts_per_square_meter'):
        yield _entry('surface.emission.strength_watts_per_square_meter', 'assumed',
                     'The number is unchanged, but the shader input has another unit (%s).' %
                     ('nits' if model == 'open_pbr_surface' else 'relative radiance'))
    for name in ('volume', 'subsurface'):
        if name in surface and surface[name].get('weight', 1):
            yield _entry('surface.' + name, 'assumed',
                         'Distances are in meters. MaterialX uses scene units, so one unit must be one meter.')
    if model == 'open_pbr_surface' and (_active(surface, slots, 'sheen', 'weight') or 'sheen_color' in slots):
        yield _entry('surface.sheen', 'approximated', 'OpenPBR fuzz scatters light differently from sheen.')


def _report(model, version, material, diagnostics, payload, **extra):
    return dict(ok=True, schema_version=1, implementation_version=VERSION, shader=model, materialx_version=version,
                id=material['id'], version=material['version'], sha256=hashlib.sha256(payload).hexdigest(), **extra,
                diagnostics=diagnostics, rendered=False, network_calls=False)


def _strict(diagnostics, strict):
    lossy = sorted({item['field'] for item in diagnostics if item['status'] != 'assumed'})
    _check(not (strict and lossy), 'UNMAPPED', 'Some values have no exact equivalent.', observed=lossy)


def _references(value):
    if isinstance(value, dict):
        if set(value) == {'id', 'version', 'path', 'sha256', 'kind'}:
            yield value
        else:
            for child in value.values():
                yield from _references(child)


def export_material(material, read=None, *, model='standard_surface', version='1.39', folder='', strict=False):
    """Return (MaterialX bytes, report) for one material3d record.

    read(path, limit) returns the bytes of a referenced file; paths are relative to the
    project. folder is where the document will be stored, in the same project.
    """
    _check(model in MODELS, 'SHADER', 'Choose a supported shader.', expected=list(MODELS))
    _check(version in MTLX_VERSIONS, 'VERSION', 'Choose a supported MaterialX version.', expected=list(MTLX_VERSIONS))
    _check((model, version) != ('open_pbr_surface', '1.38'), 'VERSION',
           'MaterialX 1.38 does not define open_pbr_surface; use 1.39.', expected='1.39', observed=version)
    material = _contract(validate_resource, material)
    _check(material['kind'] == 'material3d', 'KIND', 'Only material3d records can be exported.', expected='material3d')
    surface, slots, textures = material['surface'], material['texture_slots'], Textures()
    used = {canonical_bytes(item): item for item in _references(dict(surface=surface, slots=slots))}
    for reference in used.values():
        _check(read is not None, 'TEXTURE', 'This material has textures; give a way to read the project files.')
        textures.load(reference, read)
    _roles(surface, slots, textures)
    values = _shader_values(surface, slots, textures, model)
    writer = _Writer(model, folder)
    writer.connect(INPUTS[model]['weight'], 'float', 1.)
    for name, value in values.items():
        writer.write(name, value)
    if 'clearcoat' in values:
        for name, value in COAT[model].items():
            writer.connect(name, 'float', value)
    name = re.sub('[^A-Za-z0-9]', '_', material['id'])
    # Read the document back. What it does not return exactly is kept for this tool, and reported if it matters.
    root = parse(writer.document(version, name))
    seen = _surface(_document_values(_Reader(root, folder), root.child('SR_' + name), []), model,
                    lambda sample, slot: textures.find(sample, _role(slot)))
    units, diagnostics = {}, []
    for unit in UNITS:
        original, visible = _unit(surface, slots, unit), _unit(*seen, unit)
        if original != visible:
            units[unit] = original
            diagnostics += [_entry(field, 'carried', 'MaterialX cannot state this value on its own. '
                                   'The file keeps it for this tool, and other tools ignore it.')
                            for field in _lost(original, visible)]
    diagnostics += _notes(surface, slots, model)
    for field, present in (('graph', 'graph' in material), ('variants', material['variants'])):
        if present:
            diagnostics.append(_entry(field, 'dropped', 'Export this resource separately; it is not in the document.'))
    _strict(diagnostics, strict)
    metadata = {key: material[key] for key in ('schema_version', 'id', 'version', 'name', 'description', 'tags',
                                               'capabilities', 'render_policy') if key in material}
    metadata.update(attribution=material['provenance']['attribution'], license=material['provenance']['license'],
                    textures=[used[key] for key in sorted(used)], units=units)
    kept = json.dumps(metadata, sort_keys=True, separators=(',', ':'), allow_nan=False)
    # MaterialX libraries write "<" unescaped when they save a document, which is not valid XML.
    for character in '<>&':
        kept = kept.replace(character, '\\u%04x' % ord(character))
    payload = writer.document(version, name, kept)
    _check(len(payload) <= MAX_DOCUMENT_BYTES, 'LIMIT', 'The MaterialX document would be too large.',
           expected=MAX_DOCUMENT_BYTES, observed=len(payload))
    return payload, _report(model, version, material, diagnostics, payload, textures=len(used))


def _roles(surface, slots, textures):
    """The checks that Registry makes on resolved textures, for the textures of one material."""
    wanted = [(slot['texture'], _role(name), slot['channels']) for name, slot in slots.items()]
    wanted += [(surface[name]['texture'], name, 'rgb' if name == 'normal' else 'r')
               for name in ('normal', 'height', 'displacement', 'occlusion') if name in surface]
    if 'normal' in surface.get('clearcoat', {}):
        wanted.append((surface['clearcoat']['normal']['texture'], 'normal', 'rgb'))
    for reference, role, channels in wanted:
        _check(textures[reference]['role'] == role, 'ROLE', 'A texture has the wrong role for its slot.', role)
        _check(textures[reference]['channels'] > 'rgba'.index(channels[-1]), 'CHANNEL',
               'A slot reads a channel that its texture does not have.', role)


# --- XML --------------------------------------------------------------------------------------

class Element:
    __slots__ = ('tag', 'attributes', 'children', 'parent')

    def __init__(self, tag, attributes, parent):
        self.tag, self.attributes, self.children, self.parent = tag, attributes, [], parent

    def get(self, name):
        return self.attributes.get(name)

    def child(self, name, tag=None):
        return next((item for item in self.children if item.get('name') == name and tag in (None, item.tag)), None)

    def inherited(self, name):
        """The value of an attribute that applies to everything below the element that sets it."""
        element = self
        while element is not None:
            if name in element.attributes:
                return element.attributes[name]
            element = element.parent
        return None


def parse(payload):
    """Parse a bounded MaterialX document. DTDs, entities and includes are refused."""
    _check(isinstance(payload, bytes) and 0 < len(payload) <= MAX_DOCUMENT_BYTES, 'LIMIT',
           'Expected a MaterialX document within the size limit.', expected=MAX_DOCUMENT_BYTES)
    parser = expat.ParserCreate('utf-8')
    top, stack, count = [], [], 0

    def refuse(*_):
        _check(False, 'UNSAFE', 'DOCTYPE, entity and external declarations are not allowed.')

    def start(tag, attributes):
        nonlocal count
        count += 1
        _check(count <= MAX_ELEMENTS and len(stack) < MAX_DEPTH and len(attributes) <= MAX_ATTRIBUTES, 'LIMIT',
               'The document has too many elements or attributes, or is nested too deeply.')
        _check(':' not in tag and tag != 'include', 'UNSAFE', 'Includes and foreign XML elements are not allowed.')
        element = Element(tag, attributes, stack[-1] if stack else None)
        (stack[-1].children if stack else top).append(element)
        stack.append(element)
    parser.StartDoctypeDeclHandler = parser.EntityDeclHandler = parser.ExternalEntityRefHandler = refuse
    parser.StartElementHandler = start
    parser.EndElementHandler = lambda tag: stack.pop()
    try:
        parser.Parse(payload, True)
    except expat.ExpatError as exc:
        raise RigError('LOOKDEV_MTLX_XML', 'The document is not well-formed UTF-8 XML.', stage='lookdev-materialx',
                       observed=dict(line=exc.lineno, column=exc.offset)) from None
    root = top[0]
    _check(root.tag == 'materialx', 'XML', 'The root element must be materialx.')
    _check(root.get('version') in MTLX_VERSIONS, 'VERSION', 'Only MaterialX 1.38 and 1.39 documents are supported.',
           expected=list(MTLX_VERSIONS))
    pending = [root]
    while pending:
        element = pending.pop()
        names = [item.get('name') for item in element.children if item.get('name') is not None]
        _check(len(names) == len(set(names)), 'DUPLICATE', 'Two elements in the same place have the same name.')
        # Every file reference is checked, also the ones that the material does not use.
        if element.get('type') == 'filename' and element.get('value'):
            _safe_path((element.inherited('fileprefix') or '') + element.get('value'))
        pending += element.children
    return root


def _safe_path(value):
    try:
        return portable_path(value)
    except RigError:
        raise RigError('LOOKDEV_MTLX_PATH', 'File references must be relative paths inside the project folder.',
                       stage='lookdev-materialx') from None


# --- Import -----------------------------------------------------------------------------------

def _numbers(element, size=None):
    """Read a finite numeric value; size is the expected count."""
    text, kind = element.get('value'), element.get('type')
    size = size or SIZES.get(kind)
    parts = [part.strip(' \t\r\n') for part in (text or '').split(',')]
    if size is None or element.get('unit') not in (None, 'degree', 'meter'):
        raise _Unsupported('It has an unsupported type or unit.')
    _check(len(parts) == size and all(len(part) <= 64 and NUMBER.fullmatch(part) for part in parts), 'VALUE',
           'A numeric value does not match its type.')
    values = tuple(map(float, parts))
    _check(all(map(math.isfinite, values)), 'VALUE', 'Numbers must be finite.')
    return values


def _multiply(first, second):
    if len(first.coefficient) < len(second.coefficient):
        first, second = second, first
    factors = second.coefficient * (len(first.coefficient) if len(second.coefficient) == 1 else 1)
    if len(factors) != len(first.coefficient):
        raise _Unsupported('It multiplies values of different sizes.')
    return Product(tuple(a * b for a, b in zip(first.coefficient, factors)), first.samples + second.samples)


class _Reader:
    """Evaluates the node patterns that a contract surface can hold."""

    def __init__(self, root, folder):
        self.root, self.folder, self.visits = root, folder, 0

    def follow(self, element, depth=0):
        """Return the node or constant element that an input or output reads."""
        self.visits += 1
        _check(self.visits <= MAX_NODE_VISITS, 'LIMIT', 'The node graph is too large.')
        if depth > MAX_DEPTH:
            raise _Unsupported('Its nodes form a loop or a very long chain.')
        attributes, target = element.attributes, None
        scope = element.parent if element.tag == 'output' else element.parent.parent
        if 'interfacename' in attributes:
            target = scope.child(attributes['interfacename'], 'input') if scope is not None else None
        elif 'nodegraph' in attributes:
            graph = self.root.child(attributes['nodegraph'], 'nodegraph')
            outputs = [] if graph is None else [item for item in graph.children if item.tag == 'output']
            name = attributes.get('output')
            target = next((item for item in outputs if name in (None, item.get('name'))), None) \
                if name is not None or len(outputs) == 1 else None
        elif 'nodename' in attributes:
            node = scope.child(attributes['nodename']) if scope is not None else None
            if node is None or attributes.get('output', 'out') != 'out':
                raise _Unsupported('It reads a node or output that is missing.')
            return node
        elif 'value' in attributes:
            return element
        if target is None:
            raise _Unsupported('It has no value or reads something that is missing.')
        return self.follow(target, depth + 1)

    def literal(self, node, name):
        """The constant that an input of a node holds, or None if the input is absent."""
        element = node.child(name, 'input')
        found = None if element is None else self.follow(element)
        if found is not None and found.tag not in ('input', 'output'):
            raise _Unsupported('It needs a constant where the document has a node.')
        return found

    def constant(self, node, name, default, size=1):
        found = self.literal(node, name)
        if found is None:
            return default if isinstance(default, tuple) else (default,)
        return _numbers(found, size)

    def string(self, node, name, default):
        found = self.literal(node, name)
        return default if found is None else found.get('value')

    def color(self, element, values):
        """Convert a constant color to linear sRGB."""
        space = element.inherited('colorspace')
        if space in (None, '', 'none', 'lin_rec709'):
            return values
        if space == 'srgb_texture':
            return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in values)
        raise _Unsupported('Its color space is not supported.')

    def product(self, element, depth=0):
        found = self.follow(element, depth)
        if found.tag in ('input', 'output'):
            values = _numbers(found)
            return Product(self.color(found, values) if (found.get('type') or '').startswith('color') else values)
        if depth > MAX_DEPTH:
            raise _Unsupported('Its nodes form a loop or a very long chain.')
        if found.tag == 'image':
            return Product((1.,), (self.image(found),))

        def operand(name, default=None):
            child = found.child(name, 'input')
            if child is None and default is None:
                raise _Unsupported('One of its nodes has no input.')
            return default if child is None else self.product(child, depth + 1)
        if found.tag == 'multiply':
            return _multiply(operand('in1'), operand('in2', Product((1.,))))
        if found.tag in ('convert', 'dot'):
            result = operand('in')
            if found.get('type') in ('color3', 'vector3'):
                result = replace(result, coefficient=result.coefficient[:3],
                                 samples=tuple(replace(item, channels='rgb') if item.channels == 'rgba' else item
                                               for item in result.samples))
            return result
        if found.tag in ('extract', 'swizzle'):
            result = operand('in')
            if found.tag == 'extract':
                index = self.constant(found, 'index', 0.)[0]
            else:
                index = {**dict(zip('rgba', range(4))), **dict(zip('xyzw', range(4)))}.get(
                    self.string(found, 'channels', ''), -1)
            if (len(result.samples) != 1 or index not in range(len(result.samples[0].channels))
                    or len(result.samples[0].channels) < 2):
                raise _Unsupported('It takes a channel in a way that is not supported.')
            sample, index = result.samples[0], int(index)
            channel = sample.channels[index]
            if sample.encoding == 'srgb' and channel != 'a':
                raise _Unsupported('It reads one channel of an sRGB color image.')
            return Product((result.coefficient[index if len(result.coefficient) > 1 else 0],),
                           (replace(sample, channels=channel, encoding='data'),))
        raise _Unsupported('It uses a node type that is not supported.')

    def placement(self, element, depth=0):
        """Return the affine placement that a texture coordinate input states, and its UV set."""
        node = self.follow(element, depth)
        if depth > MAX_DEPTH:
            raise _Unsupported('Its nodes form a loop or a very long chain.')
        if node.tag == 'texcoord':
            index = self.constant(node, 'index', 0.)[0]
            if index not in range(8):
                raise _Unsupported('It uses a UV set above 7.')
            return IDENTITY, int(index)

        def upstream(name):
            child = node.child(name, 'input')
            if child is None:
                raise _Unsupported('One of its nodes has no input.')
            return self.placement(child, depth + 1)

        def pair(name, default):
            child = node.child(name, 'input')
            size = 1 if child is not None and child.get('type') == 'float' else 2
            value = self.constant(node, name, (default,) * 2, size)
            return value * 2 if len(value) == 1 else value

        def turned(matrix, degrees):
            angle = math.radians(degrees)
            c, s = math.cos(angle), math.sin(angle)
            a, b, c2, d, x, y = matrix
            return (c * a + s * c2, c * b + s * d, -s * a + c * c2, -s * b + c * d, c * x + s * y, -s * x + c * y)

        def scaled(matrix, x, y):
            return (matrix[0] * x, matrix[1] * x, matrix[2] * y, matrix[3] * y, matrix[4] * x, matrix[5] * y)

        def moved(matrix, x, y):
            return (*matrix[:4], matrix[4] + x, matrix[5] + y)
        if node.tag in ('multiply', 'divide', 'add', 'subtract'):
            matrix, index = upstream('in1')
            x, y = pair('in2', 1. if node.tag in ('multiply', 'divide') else 0.)
            if node.tag == 'divide':
                if not x or not y:
                    raise _Unsupported('The texture placement divides by zero.')
                x, y = 1 / x, 1 / y
            elif node.tag == 'subtract':
                x, y = -x, -y
            return (scaled if node.tag in ('multiply', 'divide') else moved)(matrix, x, y), index
        if node.tag == 'rotate2d':
            matrix, index = upstream('in')
            return turned(matrix, self.constant(node, 'amount', 0.)[0]), index
        if node.tag == 'place2d':
            matrix, index = upstream('texcoord')
            (px, py), (sx, sy), (ox, oy) = pair('pivot', 0.), pair('scale', 1.), pair('offset', 0.)
            degrees = self.constant(node, 'rotate', 0.)[0]
            if not sx or not sy or self.constant(node, 'operationorder', 0.)[0]:
                raise _Unsupported('The texture placement is not supported.')
            matrix = turned(scaled(moved(matrix, -px, -py), 1 / sx, 1 / sy), degrees)
            return moved(matrix, px - ox, py - oy), index
        raise _Unsupported('The texture placement uses a node type that is not supported.')

    def image(self, node):
        file = node.child('file', 'input')
        kind = node.get('type')
        if file is None or kind not in CHANNELS:
            raise _Unsupported('It reads an image without a file or with an unsupported type.')
        source = self.follow(file)
        if source.get('type') != 'filename' or not source.get('value'):
            raise _Unsupported('It reads an image without a file.')
        for name in ('layer', 'framerange'):
            if self.string(node, name, ''):
                raise _Unsupported('It uses an image layer or frame range.')
        modes = {self.string(node, name, 'periodic') for name in ('uaddressmode', 'vaddressmode')}
        wrap = next((name for name, mode in WRAPS.items() if modes == {mode}), None)
        filtering = {'closest': 'nearest', 'linear': 'linear'}.get(self.string(node, 'filtertype', 'linear'))
        if wrap is None or filtering is None:
            raise _Unsupported('It uses an address or filter mode that the contract does not have.')
        placement, texcoord = IDENTITY, 0
        if node.child('texcoord', 'input') is not None:
            placement, texcoord = self.placement(node.child('texcoord', 'input'))
            _slot_transform(placement)
        encoding = 'data'
        if kind.startswith('color'):
            space = source.inherited('colorspace')
            encoding = {'srgb_texture': 'srgb', 'lin_rec709': 'linear-srgb', 'none': 'linear-srgb', '': 'linear-srgb',
                        None: 'linear-srgb'}.get(space)
            if encoding is None:
                raise _Unsupported('Its color space is not supported.')
        path = (source.inherited('fileprefix') or '') + source.get('value')
        return Sample(_safe_path((self.folder + '/' if self.folder else '') + path), CHANNELS[kind], encoding, wrap,
                      filtering, texcoord, placement)

    def opacity(self, element, depth=0):
        node = self.follow(element, depth)
        if node.tag == 'convert' and node.child('in', 'input') is not None:
            return self.opacity(node.child('in', 'input'), depth + 1)
        if node.tag == 'ifgreatereq' and node.child('value1', 'input') is not None:
            if self.constant(node, 'in1', 0.) != (1.,) or self.constant(node, 'in2', 0.) != (0.,):
                raise _Unsupported('It uses a condition that is not an alpha mask.')
            return Mask(self.scalar(self.product(node.child('value1', 'input')), 2), self.constant(node, 'value2', 0.)[0])
        return self.scalar(self.product(element), 2)

    @staticmethod
    def scalar(value, images=1):
        coefficient = value.coefficient
        if len(coefficient) == 3 and _close(*coefficient[:2]) and _close(*coefficient[1:]):
            coefficient = coefficient[:1]
        if len(coefficient) != 1 or len(value.samples) > images or any(len(x.channels) != 1 for x in value.samples):
            raise _Unsupported('It needs one number, or one channel of one image.')
        return Product(coefficient, value.samples)

    @staticmethod
    def triple(value):
        coefficient = value.coefficient * (3 if len(value.coefficient) == 1 else 1)
        if len(coefficient) != 3 or len(value.samples) > 1 or any(x.channels != 'rgb' for x in value.samples):
            raise _Unsupported('It needs one color, or one color image.')
        return Product(coefficient, value.samples)

    def normal(self, element):
        node = self.follow(element)
        if node.tag == 'normal':
            return None
        if (node.tag != 'normalmap' or self.string(node, 'space', 'tangent') != 'tangent'
                or any(node.child(name, 'input') is not None for name in ('normal', 'tangent', 'bitangent'))):
            raise _Unsupported('It is not a plain tangent-space normal map.')
        source = node.child('in', 'input')
        value = self.product(source) if source is not None else None
        if (value is None or value.coefficient != (1.,) or len(value.samples) != 1
                or value.samples[0].channels != 'rgb' or value.samples[0].encoding == 'srgb'):
            raise _Unsupported('It is not a plain tangent-space normal map.')
        return Normal(replace(value.samples[0], encoding='data'), self.constant(node, 'scale', 1.)[0])

    def turn(self, element, model):
        if model == 'standard_surface':
            return Turn(self.scalar(self.product(element), 0).coefficient[0] % 1)
        node = self.follow(element)
        if node.tag == 'tangent':
            return Turn(0.)
        ends = [node.child(name, 'input') for name in ('in', 'axis')]
        if node.tag != 'rotate3d' or None in ends or [self.follow(item).tag for item in ends] != ['tangent', 'normal']:
            raise _Unsupported('It is not a rotation of the tangent about the normal.')
        return Turn(self.constant(node, 'amount', 0.)[0] / 360 % 1)


def _document_values(reader, shader, diagnostics):
    """Read every known shader input; report the ones that cannot be translated."""
    model, values = shader.tag, {}
    textured = {'base_color', 'metallic', 'roughness', 'transmission', 'emission_color', 'clearcoat',
                'clearcoat_roughness', 'sheen_color', 'sheen_roughness', 'anisotropy', 'film_weight'}

    def dropped(name, reason):
        diagnostics.append(_entry('shader.' + name, 'dropped', reason))
    for name, shader_input in INPUTS[model].items():
        element = shader.child(shader_input, 'input')
        if element is None:
            continue
        try:
            if name in ('normal', 'clearcoat_normal'):
                value = reader.normal(element)
                if value and name == 'clearcoat_normal' and (value.sample.placement, value.sample.texcoord) != (IDENTITY, 0):
                    raise _Unsupported('The contract has no texture placement for this map.')
            elif name == 'turn':
                value = reader.turn(element, model)
            elif name == 'opacity':
                value = reader.opacity(element)
            else:
                value = (reader.triple if name in COLORS else reader.scalar)(reader.product(element))
                if value.samples and name not in textured:
                    raise _Unsupported('The contract has no texture slot for this value.')
            if value is not None:
                values[name] = value
        except _Unsupported as exc:
            dropped(shader_input, str(exc) + ' The shader default is used.')
    coverage = values.get('opacity')
    coverage = coverage.coverage if isinstance(coverage, Mask) else coverage
    if coverage and len(coverage.samples) == 2:
        base = values.get('base_color', Product((1.,))).samples
        if not base or not any(item.channels == 'a' and _is_alpha_of(item, base[0]) for item in coverage.samples):
            del values['opacity']
            dropped(INPUTS[model]['opacity'], 'It multiplies two unrelated images. The shader default is used.')
    defaults = dict(DEFAULTS[model])
    if model == 'standard_surface' and shader.get('version') == '1.0.0':
        defaults.update(weight=.8, base_color=(1.,) * 3)
    values.setdefault('base_color', Product(defaults['base_color']))
    values['base_color'] = _multiply(values['base_color'], values.pop('weight', Product((defaults['weight'],))))
    # A color without a distance only tints transmitted light, which the contract cannot state.
    if 'depth_color' in values and not values.get('depth', Product((0.,))).coefficient[0]:
        if values.pop('depth_color').coefficient != (1.,) * 3:
            dropped(INPUTS[model]['depth_color'], 'A transmission color needs a transmission depth.')
    for shader_input, (neutral, default, weight) in UNMAPPED[model].items():
        element = shader.child(shader_input, 'input')
        gate = values.get(weight)
        if weight and not (gate and (gate.samples or gate.coefficient[0])):
            continue
        try:
            found = None if element is None else reader.follow(element)
            if found is None:
                value = default
            elif found.tag not in ('input', 'output'):
                value = found
            elif found.get('type') == 'boolean':
                value = found.get('value') == 'true'
            else:
                value = _numbers(found)
                value = value if len(value) > 1 else value[0]
        except _Unsupported:
            value = element
        if value != neutral:
            dropped(shader_input, 'The contract has no equivalent value.')
    known = {*INPUTS[model].values(), *UNMAPPED[model]}
    if any(item.tag != 'input' or item.get('name') not in known for item in shader.children):
        diagnostics.append(_entry('shader', 'dropped', 'It has inputs that its definition does not know.'))
    return values


def _choose(root, name):
    materials = [item for item in root.children if item.tag == 'surfacematerial' and name in (None, item.get('name'))]
    _check(materials, 'MATERIAL', 'The document has no matching surfacematerial.')
    _check(len(materials) == 1, 'MATERIAL', 'The document has several materials; choose one by name.',
           observed=len(materials))
    return materials[0]


def _metadata(node):
    """Read what an earlier export kept. It is a claim: the caller checks it against the shader."""
    text = node.get(METADATA)
    if text is None:
        return {}
    value = _contract(decode_json, text)
    units = value.get('units') if isinstance(value, dict) else None
    _check(isinstance(units, dict) and value.get('schema_version') == 1 and isinstance(value.get('textures'), list)
           and all(name in UNITS and isinstance(unit, dict) and set(unit) == {'surface', 'texture_slots'}
                   and all(isinstance(unit[part], dict) and set(unit[part]) <= set(UNITS[name][index])
                           for index, part in enumerate(('surface', 'texture_slots')))
                   for name, unit in units.items()), 'METADATA', 'The kept material values are damaged.')
    return value


def _new_texture(sample, slot, read, provenance, material_id):
    """Describe an image that has no texture record yet."""
    role = _role(slot)
    _check(read is not None, 'TEXTURE', 'This document has images; give a way to read the project files.')
    image = read(sample.path, MAX_IMAGE_BYTES)
    encoding = sample.encoding if slot in COLOR_SLOTS else 'data'
    try:
        from lookdev_textures import decode_texture
        decoded = decode_texture(image, role=role, encoding=encoding)
    except ImportError:
        raise RigError('LOOKDEV_MTLX_DEPENDENCY', 'Install requirements-rig.txt and Pillow to read images.',
                       stage='lookdev-materialx') from None
    except Exception as exc:  # A damaged image can fail anywhere in a decoder; none of its text is shown.
        code = exc.report['code'] if isinstance(exc, RigError) else None
        raise RigError('LOOKDEV_MTLX_IMAGE', 'An image cannot be read or does not suit its use.', asset=role,
                       stage='lookdev-materialx', observed=code) from None
    return dict(schema_version=1, kind='texture3d', id=material_id[:90] + '-' + slot.replace('_', '-'), version='1.0.0',
                dependencies=[], provenance=provenance, validation_status='structurally-valid', capabilities=[],
                file=dict(path=sample.path, sha256=hashlib.sha256(image).hexdigest(), bytes=len(image)), role=role,
                encoding=encoding, width=decoded.width, height=decoded.height, channels=decoded.channels,
                bit_depth=decoded.bit_depth, wrap=sample.wrap, filter=sample.filter,
                normal_orientation='opengl-positive-y' if role == 'normal' else 'not-applicable')


def import_material(payload, read=None, *, created_at, folder='', records='material', material=None, strict=False):
    """Return (material3d, {path: new texture3d}, report) for one material of a MaterialX document.

    read is as in export_material and folder is where the document is stored. New texture
    records get paths that start with records. Store them as canonical_bytes.
    """
    root = parse(payload)
    node = _choose(root, material)
    reader, diagnostics, kept = _Reader(root, folder), [], _metadata(node)
    connection = node.child('surfaceshader', 'input')
    try:
        shader = reader.follow(connection) if connection is not None else None
    except _Unsupported:
        shader = None
    _check(shader is not None and shader.tag in MODELS, 'SHADER', 'The material does not use a supported shader.',
           expected=list(MODELS))
    _check(not any(item.get('inherit') for item in (node, shader)), 'SHADER', 'Inherited materials are not supported.')
    for name in ('backsurfaceshader', 'displacementshader'):
        element = node.child(name, 'input')
        if element is not None and any(element.get(key) for key in ('nodename', 'nodegraph', 'output')):
            diagnostics.append(_entry('material.' + name, 'dropped', 'The contract has no equivalent value.'))
    values = _document_values(reader, shader, diagnostics)
    source = hashlib.sha256(payload).hexdigest()
    if kept:
        header = {key: kept[key] for key in ('id', 'version', 'name', 'description', 'tags', 'capabilities',
                                             'render_policy') if key in kept}
        attribution, license_ = kept.get('attribution'), kept.get('license')
    else:
        name = re.sub('[^A-Za-z0-9]+', '-', node.get('name') or '').strip('-')[:90]
        header = dict(id=name or 'material', version='1.0.0', capabilities=[], render_policy=dict(
            strict=True, allow_approximations=False, required_features=['metallic-roughness'], fallback='reject'))
        attribution, license_ = 'Unknown author; imported from MaterialX', dict(identifier=UNKNOWN, source='not stated')
        diagnostics += [_entry('surface.double_sided', 'assumed', 'MaterialX does not state it; set to false.'),
                        _entry('provenance.license', 'assumed', 'The document does not state a license this tool reads.')]
    provenance = dict(origin='import', tool='lookdev_materialx ' + VERSION, created_at=created_at, source_hashes=[source],
                      attribution=attribution, license=license_)

    def document(surface, slots):
        references = {canonical_bytes(item): item for item in _references(dict(surface=surface, slots=slots))}
        return _contract(validate_resource, dict(
            schema_version=1, kind='material3d', **header, dependencies=[references[key] for key in sorted(references)],
            provenance=provenance, validation_status='structurally-valid', workflow='metallic-roughness',
            surface=surface, texture_slots=slots, variants={}))
    textures, created = Textures(), {}
    for reference in kept.get('textures', []):
        try:
            # The record must still exist unchanged. Its image is compared with the document below.
            _check(isinstance(reference, dict) and read is not None, 'REFERENCE', 'Unusable texture reference.')
            textures.load(reference, read)
        except (RigError, KeyError, TypeError):
            continue

    def bind(sample, slot):
        reference = textures.find(sample, _role(slot))
        if reference is None:
            record = _contract(validate_resource, _new_texture(
                sample, slot, read, dict(provenance, attribution='Unknown author; image used by a MaterialX document',
                                         license=dict(identifier=UNKNOWN, source='not stated')), header['id']))
            path = '%s.%s.texture3d.json' % (records, slot.replace('_', '-'))
            reference = dict(id=record['id'], version=record['version'], kind='texture3d', path=path,
                             sha256=hashlib.sha256(canonical_bytes(record)).hexdigest())
            textures.add(reference, record)
            created[path] = record
        return reference
    _check(isinstance(header.get('id'), str), 'METADATA', 'The kept material values are damaged.')
    surface, slots = _surface(values, shader.tag, bind)
    stated = _shader_values(surface, slots, textures, shader.tag)

    def overlay(names, surface, slots):
        """Put kept values back, if the shader inputs still say the same."""
        surface, slots = dict(surface), dict(slots)
        for name in names:
            fields, slot_names = UNITS[name]
            for target, keys, part in ((surface, fields, 'surface'), (slots, slot_names, 'texture_slots')):
                for key in keys:
                    target.pop(key, None)
                target.update(deepcopy(kept['units'][name][part]))
        try:
            candidate = document(surface, slots)
            _check(all(item in textures for item in candidate['dependencies']), 'TEXTURE', 'A kept texture is missing.')
            _roles(surface, slots, textures)
        except RigError:
            return None
        return candidate if _same_inputs(_shader_values(surface, slots, textures, shader.tag), stated) else None
    units = list(kept.get('units', {}))
    result = overlay(units, surface, slots)
    if result is None:
        result = document(surface, slots)
        for name in units:
            candidate = overlay([name], result['surface'], result['texture_slots'])
            if candidate is not None:
                result = candidate
            else:
                diagnostics.append(_entry('surface.' + name, 'dropped', 'The document or its textures changed after the '
                                          'export, so the kept value was ignored and the shader value is used.'))
    if result['surface'].get('volume', {}).get('thickness_meters') == 0:
        diagnostics.append(_entry('surface.volume.thickness_meters', 'assumed',
                                  'Thickness belongs to the model; set it before rendering.'))
    diagnostics += _notes(result['surface'], result['texture_slots'], shader.tag)
    _strict(diagnostics, strict)
    used = {item['path'] for item in result['dependencies']}
    created = {path: record for path, record in created.items() if path in used}
    return result, created, _report(shader.tag, root.get('version'), result, diagnostics, payload,
                                    textures=len(result['dependencies']), new_textures=sorted(created))


# --- Command line -----------------------------------------------------------------------------

def project_reader(root):
    """Return read(path, limit) for regular files below one folder. Its errors name no path."""
    def read(path, limit):
        try:
            with open_payload(root, portable_path(path)) as (stream, _):
                payload = stream.read(limit + 1)
        except (RigError, OSError, ValueError):
            raise RigError('LOOKDEV_MTLX_FILE', 'A referenced file is missing, unsafe or not a regular file.',
                           stage='lookdev-materialx') from None
        _check(len(payload) <= limit, 'LIMIT', 'A referenced file is too large.', expected=limit)
        return payload
    return read


def _read_input(path, limit):
    path = Path(path)
    _check(path.is_file(), 'INPUT', 'The input is not a file.')
    with path.open('rb') as stream:
        payload = stream.read(limit + 1)
    _check(len(payload) <= limit, 'LIMIT', 'The input is too large.', expected=limit)
    return payload


def _folder(path, root, needed):
    """Folder of a file relative to the project, or '' when nothing depends on it."""
    folder = Path(path).resolve().parent
    if not folder.is_relative_to(root):
        _check(not needed, 'LAYOUT', 'A document with textures must be inside the project folder.')
        return ''
    name = folder.relative_to(root).as_posix()
    return '' if name == '.' else name


def _publish(files, overwrite):
    _check(overwrite or not any(path.exists() or path.is_symlink() for path in files), 'EXISTS',
           'An output file already exists; choose another name or pass --overwrite.')
    for path, payload in files.items():
        atomic_bytes(path, payload)


def _export(args):
    root = Path(args.root or Path(args.input).parent).resolve()
    material = _contract(decode_json, _read_input(args.input, MAX_RESOURCE_BYTES))
    needed = any(True for _ in _references(material))
    payload, report = export_material(material, project_reader(root), model=args.shader, version=args.materialx_version,
                                      folder=_folder(args.output, root, needed), strict=args.strict)
    _publish({Path(args.output): payload}, args.overwrite)
    return report


def _import(args):
    root = Path(args.root or Path(args.input).parent).resolve()
    payload = _read_input(args.input, MAX_DOCUMENT_BYTES)
    output = Path(args.output)
    folder = _folder(output, root, False)
    prefix = (folder + '/' if folder else '') + output.name.removesuffix('.json')
    material, textures, report = import_material(
        payload, project_reader(root), created_at=args.created_at or timestamp(), folder=_folder(args.input, root, False),
        records=prefix, material=args.material, strict=args.strict)
    if material['dependencies']:
        for path in (args.input, output):
            _folder(path, root, True)
    _publish({**{root / path: canonical_bytes(record) for path, record in textures.items()},
              output: canonical_bytes(material)}, args.overwrite)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description='Translate look-development materials to and from MaterialX.')
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export', help='Write one material3d record as a MaterialX document.')
    export.add_argument('--shader', choices=MODELS, default=MODELS[0])
    export.add_argument('--materialx-version', choices=MTLX_VERSIONS, default='1.39')
    load = commands.add_parser('import', help='Read one material of a MaterialX document as a material3d record.')
    load.add_argument('--material', help='Name of the surfacematerial, if the document has several.')
    load.add_argument('--created-at', help='UTC time for the provenance (YYYY-MM-DDTHH:MM:SSZ); default is now.')
    for command in (export, load):
        command.add_argument('--input', required=True)
        command.add_argument('--output', required=True)
        command.add_argument('--root', help='Project folder that holds the textures (default: folder of the input).')
        command.add_argument('--strict', action='store_true', help='Fail if any value has no exact equivalent.')
        command.add_argument('--overwrite', action='store_true', help='Replace existing output files.')
    args = parser.parse_args(argv)
    try:
        print(json.dumps((_export if args.command == 'export' else _import)(args), indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    except OSError as exc:
        # The full text of an OSError holds the local path.
        message = exc.strerror or 'File access failed.'
        print(json.dumps(dict(ok=False, error=dict(code='LOOKDEV_MTLX_IO', message=message)), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
