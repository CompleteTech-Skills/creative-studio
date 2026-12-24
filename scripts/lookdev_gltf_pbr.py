"""Export LookDev material3d records as glTF 2.0 materials with KHR_materials_* extensions.

Blender runs surface_material without NumPy or jsonschema, so those imports stay local.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math

from lookdev_contracts import canonical_bytes
from rig_errors import require

# What a material may need; a texture slot counts as the feature it feeds.
FEATURES = frozenset({
    'metallic-roughness', 'texture-slots', 'normal', 'occlusion', 'emission', 'opacity', 'alpha-mask', 'alpha-blend',
    'double-sided', 'specular', 'ior', 'transmission', 'volume', 'clearcoat', 'sheen', 'anisotropy', 'iridescence'})
WRAPS = {'repeat': 10497, 'clamp': 33071, 'mirror': 33648}
FILTERS = {'nearest': (9728, 9728), 'linear': (9729, 9729), 'mipmap': (9729, 9987)}  # Magnify, minify.
# Texture slot -> extension, texture field and the image channels that glTF reads there.
EXTENSION_MAPS = {
    'transmission': ('KHR_materials_transmission', 'transmissionTexture', 'r'),
    'thickness': ('KHR_materials_volume', 'thicknessTexture', 'g'),
    'clearcoat': ('KHR_materials_clearcoat', 'clearcoatTexture', 'r'),
    'clearcoat_roughness': ('KHR_materials_clearcoat', 'clearcoatRoughnessTexture', 'g'),
    'sheen_color': ('KHR_materials_sheen', 'sheenColorTexture', 'rgb'),
    'sheen_roughness': ('KHR_materials_sheen', 'sheenRoughnessTexture', 'a'),
    'anisotropy': ('KHR_materials_anisotropy', 'anisotropyTexture', 'b'),
    'iridescence': ('KHR_materials_iridescence', 'iridescenceTexture', 'r')}
# Extension -> field -> (number of values, minimum, maximum), from the Khronos schemas.
UNIT, POSITIVE = (1, 0, 1), (1, math.ulp(0.), None)
FIELDS = {
    'KHR_materials_unlit': {},
    'KHR_materials_emissive_strength': dict(emissiveStrength=(1, 0, None)),
    'KHR_materials_ior': dict(ior=(1, 1, None)),
    'KHR_materials_specular': dict(specularFactor=UNIT, specularColorFactor=(3, 0, None)),
    'KHR_materials_transmission': dict(transmissionFactor=UNIT),
    'KHR_materials_volume': dict(thicknessFactor=(1, 0, None), attenuationDistance=POSITIVE, attenuationColor=(3, 0, 1)),
    'KHR_materials_clearcoat': dict(clearcoatFactor=UNIT, clearcoatRoughnessFactor=UNIT),
    'KHR_materials_sheen': dict(sheenColorFactor=(3, 0, 1), sheenRoughnessFactor=UNIT),
    'KHR_materials_anisotropy': dict(anisotropyStrength=UNIT, anisotropyRotation=(1, None, None)),
    'KHR_materials_iridescence': dict(iridescenceFactor=UNIT, iridescenceIor=(1, 1, None),
                                      iridescenceThicknessMinimum=(1, 0, None), iridescenceThicknessMaximum=(1, 0, None))}


def _check(condition, message, asset=None):
    require(condition, 'LOOKDEV_GLTF_PBR', message, asset=asset, stage='lookdev-gltf-pbr')


def surface_material(surface, reference, effective_sha256):
    """glTF factors of a validated surface. An extension without effect is left out."""
    result = dict(
        name=reference['id'], alphaMode=surface['alpha_mode'], doubleSided=surface['double_sided'],
        pbrMetallicRoughness=dict(
            baseColorFactor=[*surface['base_color'][:3], surface['base_color'][3] * surface['opacity']],
            metallicFactor=surface['metallic'], roughnessFactor=surface['roughness']),
        extras=dict(hatchLookdevReference=deepcopy(reference), hatchEffectiveSha256=effective_sha256))
    if surface['alpha_mode'] == 'MASK':
        result['alphaCutoff'] = surface['alpha_cutoff']
    extensions = {}
    if surface['ior'] != 1.5:
        extensions['KHR_materials_ior'] = dict(ior=surface['ior'])
    item = surface.get('specular')
    if item and (item['strength'] != 1 or item['color'] != [1, 1, 1]):
        extensions['KHR_materials_specular'] = dict(specularFactor=item['strength'], specularColorFactor=list(item['color']))
    if surface.get('transmission', 0):
        extensions['KHR_materials_transmission'] = dict(transmissionFactor=surface['transmission'])
    item = surface.get('volume')
    if item and item['thickness_meters']:
        extensions['KHR_materials_volume'] = dict(
            thicknessFactor=item['thickness_meters'], attenuationDistance=item['attenuation_distance_meters'],
            attenuationColor=list(item['attenuation_color']))
    item = surface.get('clearcoat')
    if item and item['weight']:
        extensions['KHR_materials_clearcoat'] = dict(clearcoatFactor=item['weight'], clearcoatRoughnessFactor=item['roughness'])
    item = surface.get('sheen')
    if item and item['weight'] and any(item['color']):
        extensions['KHR_materials_sheen'] = dict(sheenColorFactor=[x * item['weight'] for x in item['color']],
                                                 sheenRoughnessFactor=item['roughness'])
    item = surface.get('anisotropy')
    if item and item['strength']:
        # Both conventions turn counterclockwise from the tangent, so the angle keeps its sign.
        extensions['KHR_materials_anisotropy'] = dict(
            anisotropyStrength=item['strength'],
            anisotropyRotation=item['rotation_radians'] + math.atan2(item['direction'][1], item['direction'][0]))
    item = surface.get('iridescence')
    if item and item['weight']:
        # Without a thickness map glTF uses the maximum, and the contract has no such map.
        extensions['KHR_materials_iridescence'] = dict(iridescenceFactor=item['weight'], iridescenceIor=item['ior'],
                                                       iridescenceThicknessMaximum=item['thickness_max_nanometers'])
    item = surface.get('emission')
    if item and item['strength_watts_per_square_meter'] and any(item['color']):
        result['emissiveFactor'] = list(item['color'])
        if item['strength_watts_per_square_meter'] != 1:
            extensions['KHR_materials_emissive_strength'] = dict(emissiveStrength=item['strength_watts_per_square_meter'])
    if extensions:
        result['extensions'] = extensions
    return result


class _Images:
    """Adds verified textures to a geometry and remembers what each image holds."""

    def __init__(self, geometry, registry, payloads, limits):
        self.geometry, self.registry, self.payloads, self.limits = geometry, registry, payloads, limits
        self.seen = {}

    def _load(self, reference):
        from lookdev_textures import Limits, verify_texture_document
        from rig_models import TextureImage
        record = self.registry.get(reference)
        payload = self.payloads.get(record['file']['path'])
        _check(isinstance(payload, bytes), 'The image bytes of a texture are missing.', record['id'])
        decoded = verify_texture_document(record, payload, limits=self.limits or Limits())
        _check(decoded.format in ('PNG', 'JPEG'), 'glTF stores PNG or JPEG images only.', record['id'])
        _check(record['encoding'] != 'linear-srgb', 'glTF reads color images as sRGB; convert the image first.', record['id'])
        images, pixels = self.geometry.images, decoded.pixels
        image = next((i for i, item in enumerate(images) if item.data == payload), len(images))
        if image == len(images):
            images.append(TextureImage(record['id'], 'image/' + decoded.format.lower(), payload))
        magnify, minify = FILTERS[record['filter']]
        sampler = dict(magFilter=magnify, minFilter=minify, wrapS=WRAPS[record['wrap']], wrapT=WRAPS[record['wrap']])
        return dict(
            index=_add(self.geometry.textures, dict(sampler=_add(self.geometry.samplers, sampler), source=image)),
            gray=bool((pixels[..., :1] == pixels[..., :3]).all()),
            ones={name for i, name in enumerate('rgba') if (pixels[..., i] == 1).all()},
            straight=bool((pixels[..., 0] == 1).all() and (abs(pixels[..., 1] - .5) <= 1 / 255).all()))

    def __call__(self, reference):
        key = canonical_bytes(reference)
        if key not in self.seen:
            self.seen[key] = self._load(reference)
        return self.seen[key]

    def info(self, slot, channels):
        """glTF texture reference for a slot, if the image has its values where glTF looks for them."""
        image, identifier = self(slot['texture']), slot['texture']['id']
        _check(slot['channels'] == channels or (image['gray'] and {slot['channels'], channels} <= set('rgb')),
               'glTF reads this value from channel ' + channels.upper() + '; pack the image that way.', identifier)
        _check(slot['scale'][2] == 1 and slot['offset'][2] == 0, 'A texture placement must be two-dimensional.', identifier)
        result = dict(index=image['index'])
        if slot['texcoord']:
            result['texCoord'] = slot['texcoord']
        transform = {}
        if any(slot['offset'][:2]):
            transform['offset'] = slot['offset'][:2]
        if slot['rotation_radians']:
            transform['rotation'] = slot['rotation_radians']
        if slot['scale'][:2] != [1, 1]:
            transform['scale'] = slot['scale'][:2]
        if transform:
            result['extensions'] = dict(KHR_texture_transform=transform)
        return result


def _add(items, value):
    if value not in items:
        items.append(value)
    return items.index(value)


def _folded_surface(effective):
    """Surface with every slot strength multiplied in. A slot without a surface value stands alone."""
    surface, slots = effective['surface'], effective['texture_slots']
    strength = {name: slot['strength'] for name, slot in slots.items()}
    if 'transmission' in slots:
        surface['transmission'] = surface.get('transmission', 1) * strength['transmission']
    if {'clearcoat', 'clearcoat_roughness'} & set(slots):
        item = surface.setdefault('clearcoat', dict(weight=int('clearcoat' in slots),
                                                    roughness=int('clearcoat_roughness' in slots)))
        item['weight'] *= strength.get('clearcoat', 1)
        item['roughness'] *= strength.get('clearcoat_roughness', 1)
    if {'sheen_color', 'sheen_roughness'} & set(slots):
        item = surface.setdefault('sheen', dict(weight=1, color=[1, 1, 1], roughness=1))
        item['weight'] *= strength.get('sheen_color', 1)
        item['roughness'] *= strength.get('sheen_roughness', 1)
    if 'anisotropy' in slots:
        surface.setdefault('anisotropy', dict(strength=1, direction=[1, 0], rotation_radians=0))
        surface['anisotropy']['strength'] *= strength['anisotropy']
    if 'emission' in slots:
        surface.setdefault('emission', dict(color=[1, 1, 1], strength_watts_per_square_meter=1))
        surface['emission']['strength_watts_per_square_meter'] *= strength['emission']
    for slot, name, field in (('thickness', 'volume', 'thickness_meters'), ('iridescence', 'iridescence', 'weight')):
        if slot in slots:
            _check(name in surface, 'The ' + slot + ' texture needs the ' + name + ' values of the surface.')
            surface[name][field] *= strength[slot]
    surface['base_color'][:3] = [x * strength.get('base_color', 1) for x in surface['base_color'][:3]]
    for name in ('metallic', 'roughness', 'opacity'):
        surface[name] *= strength.get(name, 1)
    item = surface.get('iridescence', {})
    _check(not item.get('weight') or item['thickness_min_nanometers'] == item['thickness_max_nanometers'],
           'A film thickness range needs a thickness texture, which the contract lacks; use equal limits.')
    return surface, slots


def _core_maps(material, surface, slots, images):
    """Attach the maps of core glTF. Returns the slots that were used."""
    pbr, used = material['pbrMetallicRoughness'], set()
    if 'base_color' in slots:
        slot = slots['base_color']
        pbr['baseColorTexture'] = images.info(dict(slot, channels='rgb'), 'rgb')
        used.add('base_color')
    if surface['alpha_mode'] != 'OPAQUE':
        alpha = slots.get('base_color', {}).get('channels') == 'rgba'
        if 'opacity' in slots:
            info = images.info(slots['opacity'], 'a')
            _check(not alpha and pbr.setdefault('baseColorTexture', info) == info and
                   ('base_color' in slots or set('rgb') <= images(slots['opacity']['texture'])['ones']),
                   'glTF reads opacity from the alpha of the base color image; combine the two images.')
            used.add('opacity')
        elif 'base_color' in slots:
            _check(alpha or 'a' in images(slots['base_color']['texture'])['ones'],
                   'glTF would also use the alpha of the base color image; select channels rgba or remove it.')
    # One image holds roughness (G) and metallic (B), and each one multiplies its factor.
    pair = {name: images.info(slots[name], channel) for name, channel in (('roughness', 'g'), ('metallic', 'b'))
            if name in slots and surface[name]}
    for name, other, channel in (('roughness', 'metallic', 'b'), ('metallic', 'roughness', 'g')):
        if name in pair:
            _check(pair.get(other) == pair[name] or other not in pair and (
                   surface[other] == 0 or channel in images(slots[name]['texture'])['ones']),
                   'glTF reads roughness (G) and metallic (B) from one image; pack them together.')
            pbr['metallicRoughnessTexture'] = pair[name]
            used.add(name)
    for name, field, limit in (('normal', 'normalTexture', 'scale'), ('occlusion', 'occlusionTexture', 'strength')):
        slot = slots.get(name) or (_embedded(surface[name], name) if name in surface else None)
        if slot and slot['strength']:
            material[field] = images.info(slot, 'rgb' if name == 'normal' else 'r')
            if slot['strength'] != 1:
                material[field][limit] = slot['strength']
            used.add(name)
    if 'emission' in slots and 'emissiveFactor' in material:
        material['emissiveTexture'] = images.info(slots['emission'], 'rgb')
        used.add('emission')
    return used


def _embedded(item, role):
    return dict(texture=item['texture'], channels='rgb' if role == 'normal' else 'r', texcoord=0, scale=[1, 1, 1],
                offset=[0, 0, 0], rotation_radians=0, strength=item['strength'])


def _translate(registry, reference, images):
    compatibility = registry.check_material_compatibility(reference, FEATURES)
    _check(not compatibility['missing'], 'glTF cannot store: ' + ', '.join(compatibility['missing']) + '.')
    effective = registry.effective_material(reference)
    surface, slots = _folded_surface(effective)
    material = surface_material(surface, reference, effective['sha256'])
    used = _core_maps(material, surface, slots, images)
    extensions = material.get('extensions', {})
    for name, (extension, field, channel) in EXTENSION_MAPS.items():
        if name in slots and extension in extensions:
            extensions[extension][field] = images.info(slots[name], channel)
            used.add(name)
    if 'anisotropy' in used:
        _check(images(slots['anisotropy']['texture'])['straight'],
               'glTF reads a direction from R and G of an anisotropy image; set them to 255 and 128 for none.')
    coat = surface.get('clearcoat', {})
    if 'KHR_materials_clearcoat' in extensions and coat.get('normal', {}).get('strength'):
        info = extensions['KHR_materials_clearcoat']['clearcoatNormalTexture'] = images.info(
            _embedded(coat['normal'], 'normal'), 'rgb')
        if coat['normal']['strength'] != 1:
            info['scale'] = coat['normal']['strength']
    return material, dict(material=reference['id'], version=reference['version'], effective_sha256=effective['sha256'],
                          unused_slots=sorted(set(slots) - used))


def _texture_infos(material):
    from rig_models import _MATERIAL_TEXTURE_SLOTS
    extensions = material.get('extensions', {})
    for owner, fields in ((material.get('pbrMetallicRoughness', {}), ('baseColorTexture', 'metallicRoughnessTexture')),
                          (material, ('normalTexture', 'occlusionTexture', 'emissiveTexture')),
                          *((extensions.get(name, {}), fields) for name, fields in _MATERIAL_TEXTURE_SLOTS.items())):
        yield from ((field, owner[field]) for field in fields if field in owner)


def _check_material(material, label):
    """Refuse what the Khronos schemas or the validator reject. Returns the extensions in use."""
    from rig_models import _MATERIAL_TEXTURE_SLOTS, _material_number, _material_vector
    extensions = material.get('extensions', {})
    _check(set(extensions) <= set(FIELDS), 'The material uses an extension that this exporter does not know.', label)
    for name, extension in extensions.items():
        fields = FIELDS[name]
        _check(isinstance(extension, dict) and
               set(extension) <= {*fields, *_MATERIAL_TEXTURE_SLOTS.get(name, ()), 'extras'},
               'A material extension has an unknown field.', label + ':' + name)
        for field, (width, minimum, maximum) in fields.items():
            if field not in extension or (field, extension[field]) == ('ior', 0):  # Zero turns Fresnel off.
                continue
            where = label + ':' + name + ':' + field
            if width == 1:
                _material_number(extension[field], where, minimum=minimum, maximum=maximum)
            else:
                _material_vector(extension[field], width, where, minimum=minimum, maximum=maximum)
    used, coordinates = set(extensions), set()
    for field, info in _texture_infos(material):
        own = {'normalTexture': 'scale', 'clearcoatNormalTexture': 'scale', 'occlusionTexture': 'strength'}.get(field, 'index')
        transform = info.get('extensions', {})
        _check(set(info) <= {'index', 'texCoord', 'extensions', 'extras', own} and
               set(transform) <= {'KHR_texture_transform'} and
               set(transform.get('KHR_texture_transform', {})) <= {'offset', 'rotation', 'scale', 'texCoord', 'extras'},
               'A texture reference has an unknown field.', label + ':' + field)
        used.update(transform)
        if field in ('normalTexture', 'clearcoatNormalTexture', 'anisotropyTexture'):
            coordinates.add(info.get('texCoord', 0))
    _check(len(coordinates) <= 1, 'Normal, clearcoat normal and anisotropy maps must share one UV set.', label)
    _check('KHR_materials_unlit' not in extensions or len(extensions) == 1,
           'An unlit material cannot have other material extensions.', label)
    _check('KHR_materials_emissive_strength' not in extensions or any(material.get('emissiveFactor', ())),
           'An emissive strength needs an emissive factor above zero.', label)
    if 'KHR_materials_volume' in extensions:
        _check('KHR_materials_transmission' in extensions, 'A volume needs transmission to be visible.', label)
        _check(not extensions['KHR_materials_volume'].get('thicknessFactor') or not material.get('doubleSided'),
               'A volume needs a closed mesh, so the material must not be double-sided.', label)
    return used


def check_extensions(geometry, slots=None):
    """Strictly check the materials (or only these slots) and return their sorted extension names."""
    from rig_models import _validate_materials
    _validate_materials(geometry)
    chosen = range(len(geometry.materials)) if slots is None else slots
    used = set().union(*(_check_material(geometry.materials[slot], 'material-' + str(slot)) for slot in chosen))
    for mesh in geometry.meshes:
        extensions = geometry.materials[mesh.material].get('extensions', {})
        anisotropy = extensions.get('KHR_materials_anisotropy', {})
        if mesh.material in chosen and anisotropy.get('anisotropyStrength') and 'TANGENT' not in mesh.attributes:
            coordinate = anisotropy.get('anisotropyTexture', {}).get('texCoord', 0)
            _check('TEXCOORD_0' in mesh.attributes and coordinate == 0,
                   'Anisotropy needs tangents or the first UV set to define its direction.', mesh.id)
    return sorted(used)


def apply_materials(geometry, registry, assignments, payloads=None, *, limits=None):
    """Return a copy of the geometry with material3d records in some material slots, and a report.

    ``assignments`` maps a material slot to an exact material reference. ``payloads``
    maps texture paths to image bytes, as for Registry. ``limits`` are the
    lookdev_textures.Limits for decoding. Images that a replaced material used stay.
    """
    from rig_models import validate_geometry
    _check(isinstance(assignments, dict) and bool(assignments) and
           all(type(slot) is int and 0 <= slot < len(geometry.materials) for slot in assignments),
           'Assign materials to existing material slots.')
    _check(payloads is None or isinstance(payloads, dict), 'Payloads must map texture paths to bytes.')
    result = replace(geometry, materials=deepcopy(geometry.materials), images=list(geometry.images),
                     textures=deepcopy(geometry.textures), samplers=deepcopy(geometry.samplers))
    images, report = _Images(result, registry, payloads or {}, limits), []
    for slot, reference in sorted(assignments.items()):
        result.materials[slot], entry = _translate(registry, reference, images)
        report.append(dict(slot=slot, **entry))
    validate_geometry(result)
    used = check_extensions(result, assignments)
    result.extensions_used = [*geometry.extensions_used, *(name for name in used if name not in geometry.extensions_used)]
    return result, dict(materials=report, extensions=used)
