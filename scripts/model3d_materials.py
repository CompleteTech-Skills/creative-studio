"""Give parts of a model a plain material and bind checked PNG/JPEG pictures to it.

Every call returns an edited copy; the given Geometry and the picture bytes stay
as they are. glTF ignores what a picture says about its own color space and has
no way to report a picture that cannot work in its slot, so those are refused
here, before they turn into a model that looks wrong or fails the validator.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import struct

import numpy as np

from rig_contracts import DEFAULT_LIMITS, validate_contract
from rig_errors import require
from rig_import import _decode_texture
from rig_models import Geometry, TextureImage, validate_geometry

# Role -> glTF material slots. 'orm' is one picture with occlusion in red,
# roughness in green and metalness in blue.
ROLES = {'base-color': ('baseColorTexture',), 'emissive': ('emissiveTexture',),
         'normal': ('normalTexture',), 'occlusion': ('occlusionTexture',),
         'metallic-roughness': ('metallicRoughnessTexture',),
         'orm': ('occlusionTexture', 'metallicRoughnessTexture')}
COLOR_ROLES = ('base-color', 'emissive')
WRAP = {'repeat': 10497, 'mirror': 33648, 'clamp': 33071}
MAX_SIDE = 16384
_PBR_SLOTS = ('baseColorTexture', 'metallicRoughnessTexture')
_MATERIAL_KEYS = {'name', 'pbrMetallicRoughness', 'emissiveFactor', 'alphaMode', 'alphaCutoff', 'doubleSided'}
_PBR_KEYS = {'baseColorFactor', 'metallicFactor', 'roughnessFactor'}


def _limits(limits):
    require(limits is None or isinstance(limits, dict), 'MODEL3D_MATERIAL_LIMIT', 'Limits must be a mapping.')
    return validate_contract({**DEFAULT_LIMITS, **(limits or {})}, 'Limits')


def _geometry(geometry, limits):
    require(isinstance(geometry, Geometry) and all(isinstance(i, TextureImage) and isinstance(i.data, bytes)
                                                   for i in geometry.images),
            'MODEL3D_MATERIAL_PARAMETER', 'Expected native Geometry with native image bytes.')
    validate_geometry(geometry, limits)


def _text(value):
    # isprintable is false for control characters and for text that UTF-8 cannot hold.
    return isinstance(value, str) and 0 < len(value) <= 256 and value.isprintable() and value == value.strip()


def assign_material(geometry, mesh_ids, material, *, limits=None):
    """Return a copy in which the named parts use this plain glTF material.

    Other parts keep theirs, also when they shared one. An equal material that
    is already there is used again. Pictures are bound with bind_texture.
    """
    limits = _limits(limits)
    _geometry(geometry, limits)
    known = geometry.by_id()
    require(isinstance(mesh_ids, (list, tuple)) and len(mesh_ids) > 0
            and all(isinstance(key, str) and key in known for key in mesh_ids)
            and len(set(mesh_ids)) == len(mesh_ids),
            'MODEL3D_MATERIAL_PART', 'Name existing parts, each one once.', expected=sorted(known)[:32])
    require(isinstance(material, dict), 'MODEL3D_MATERIAL_PARAMETER', 'The material must be an object.')
    pbr = material.get('pbrMetallicRoughness', {})
    require(isinstance(pbr, dict), 'MODEL3D_MATERIAL_PARAMETER', 'PBR parameters must be an object.')
    unknown = [str(key)[:64] for key in [*(set(material)-_MATERIAL_KEYS), *(set(pbr)-_PBR_KEYS)]]
    require(not unknown, 'MODEL3D_MATERIAL_PARAMETER',
            'Only plain glTF material values fit here; bind pictures with bind_texture.', observed=sorted(unknown)[:32])
    require('name' not in material or _text(material['name']), 'MODEL3D_MATERIAL_PARAMETER',
            'A material name must be 1-256 printable characters.')
    result = deepcopy(geometry)
    result.materials.append(deepcopy(material))
    validate_geometry(result, limits)
    slot = result.materials.index(result.materials[-1])
    if slot < len(result.materials)-1:
        result.materials.pop()
    for mesh in result.meshes:
        if mesh.id in mesh_ids:
            mesh.material = slot
    mode = material.get('alphaMode', 'OPAQUE')
    require('alphaCutoff' not in material or mode == 'MASK', 'MODEL3D_MATERIAL_PARAMETER',
            'alphaCutoff only works with alphaMode MASK.')
    require(mode != 'OPAQUE' or pbr.get('baseColorFactor', [1])[-1] == 1, 'MODEL3D_MATERIAL_PARAMETER',
            'An OPAQUE material ignores alpha; use alphaMode MASK or BLEND, or alpha 1.')
    return result


def _slot(items, value):
    """Index of an equal entry, or of the entry added for it."""
    if value not in items:
        items.append(value)
    return items.index(value)


def _png_chunks(data):
    """Chunks ahead of the pixels. The container was checked before."""
    result, offset = {}, 8
    while data[offset+4:offset+8] != b'IDAT':
        length, = struct.unpack_from('>I', data, offset)
        result[data[offset+4:offset+8]] = data[offset+8:offset+8+length]
        offset += length+12
    return result


def _profile_is_srgb(profile, mode):
    """Whether this ICC profile gives, within 8 of 255 steps, the colors sRGB gives."""
    from PIL import Image, ImageCms
    steps = np.linspace(0, 255, 9).round().astype(np.uint8)
    grid = np.stack(np.meshgrid(steps, steps, steps), -1).reshape(-1, 1, 3) if mode == 'RGB' else steps[:, None]
    try:
        converted = ImageCms.profileToProfile(Image.fromarray(grid), ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                              ImageCms.createProfile('sRGB'), outputMode='RGB',
                                              renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
    except (ImageCms.PyCMSError, OSError, ValueError, TypeError):
        return False
    plain = grid if mode == 'RGB' else np.repeat(grid[..., None], 3, -1)
    return int(np.abs(np.asarray(converted).astype(int)-plain).max()) <= 8


def _exif(image):
    try:
        exif = image.getexif()
        return exif.get(0x0112, 1), exif.get_ifd(0x8769).get(0xA001)
    except (SyntaxError, ValueError, OSError, KeyError, TypeError, struct.error):
        return 1, None  # Unreadable notes are ignored by viewers too.


def _is_srgb(image, data, color_space):
    chunks = _png_chunks(data) if image.format == 'PNG' else {}
    if b'cICP' in chunks:
        return chunks[b'cICP'] == bytes([1, 13, 0, 1])
    if b'iCCP' in chunks or image.info.get('icc_profile'):
        gray = image.mode in ('1', 'L', 'LA') or image.mode.startswith('I')
        return _profile_is_srgb(image.info.get('icc_profile'), 'L' if gray else 'RGB')
    if b'sRGB' in chunks:
        return True
    gamma, primaries = chunks.get(b'gAMA'), chunks.get(b'cHRM')
    return ((gamma is None or abs(int.from_bytes(gamma, 'big')-45455) <= 500)
            and (primaries is None or len(primaries) == 32 and np.abs(np.frombuffer(primaries, '>u4').astype(np.int64)
                 - [31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000]).max() <= 500)
            and color_space not in (2, 0xFFFF))


def _has_transparency(image, data):
    if image.mode == 'RGB' and 'transparency' in image.info and data[24] == 16:
        # Pillow keeps the high byte of 16-bit colors, but not of their transparent color.
        image.info['transparency'] = tuple(value >> 8 for value in image.info['transparency'])
    if image.mode.startswith('I'):
        return 'transparency' in image.info and bool((np.asarray(image) == image.info['transparency']).any())
    if 'A' not in image.getbands() and 'transparency' not in image.info:
        return False
    return image.convert('RGBA').getchannel('A').getextrema()[0] < 255


def validate_texture(image, role='base-color', *, limits=None, total_pixels=0):
    """Decode one PNG/JPEG and check that it can work in this role.

    total_pixels counts pictures already in the model, which share one budget.
    """
    from PIL import Image
    limits = _limits(limits)
    require(isinstance(role, str) and role in ROLES, 'MODEL3D_TEXTURE_BINDING', 'Unsupported texture role.',
            expected=list(ROLES))
    require(type(total_pixels) is int and total_pixels >= 0, 'MODEL3D_TEXTURE_IMAGE',
            'The pixel count so far must be a whole number, zero or more.')
    require(isinstance(image, TextureImage) and isinstance(image.data, bytes) and len(image.data) > 0,
            'MODEL3D_TEXTURE_IMAGE', 'Expected a TextureImage with its encoded bytes.')
    require(_text(image.name), 'MODEL3D_TEXTURE_IMAGE', 'A texture name must be 1-256 printable characters.')
    data = image.data
    mime, pixels = _decode_texture(data, limits, total_pixels)
    require(mime == image.mime_type, 'MODEL3D_TEXTURE_IMAGE', 'Declared and actual picture format differ.',
            expected=mime, observed=str(image.mime_type)[:64])
    with Image.open(io.BytesIO(data)) as picture:
        picture.load()
        require(max(picture.size) <= MAX_SIDE, 'RIG_LIMIT_TEXTURE', 'A texture side is too long.',
                expected=MAX_SIDE, observed=max(picture.size))
        require(picture.mode != 'CMYK', 'MODEL3D_TEXTURE_COLOR', 'glTF cannot show CMYK pictures; convert to RGB.')
        orientation, color_space = _exif(picture)
        require(orientation == 1, 'MODEL3D_TEXTURE_IMAGE',
                'The picture is stored turned, with a note to turn it back, which only some programs follow; '
                'save it upright.')
        if role in COLOR_ROLES:
            require(_is_srgb(picture, data, color_space), 'MODEL3D_TEXTURE_COLOR',
                    'The picture is not in sRGB, and glTF would show it as if it were; convert it to sRGB.')
        elif role != 'occlusion':
            values = np.asarray(picture if picture.mode.startswith('I') else picture.convert('RGB'))
            values = values.reshape(pixels, -1)
            # One even color is a fair packed map (plain white is common), never a normal map.
            require(bool((values != values[:, :1]).any())
                    or role != 'normal' and bool((values == values[0]).all()), 'MODEL3D_TEXTURE_COLOR',
                    'This role reads different data from red, green and blue, but the picture is gray.', observed=role)
        return dict(mime_type=mime, width=picture.width, height=picture.height, pixels=pixels,
                    sha256=hashlib.sha256(data).hexdigest(), transparent=_has_transparency(picture, data))


def _references(value):
    """Texture references inside a material, also in material extensions."""
    for key, item in value.items() if isinstance(value, dict) else ():
        if key != 'extras' and isinstance(item, dict):
            if key.endswith('Texture') and type(item.get('index')) is int:
                yield item
            yield from _references(item)


def _drop_unused(geometry, freed):
    """Remove textures that lost their last use, then their pictures and samplers."""
    def drop(items, users, key, candidates):
        for index in sorted(candidates, reverse=True):
            if all(user.get(key) != index for user in users):
                del items[index]
                for user in users:
                    if user.get(key, -1) > index:
                        user[key] -= 1
                yield index
    old = deepcopy(geometry.textures)
    references = [item for material in geometry.materials for item in _references(material)]
    gone = [old[index] for index in drop(geometry.textures, references, 'index', freed)]
    for items, key in ((geometry.images, 'source'), (geometry.samplers, 'sampler')):
        list(drop(items, geometry.textures, key, {texture[key] for texture in gone if key in texture}))


def bind_texture(geometry, material_slot, image, role='base-color', *, texcoord=0, wrap='repeat',
                 replace=False, limits=None):
    """Return a copy whose material shows this picture, and a report.

    The report names the parts that use the material, the values that multiply
    the picture, and what replace=True took out. Those values stay, except that
    a missing emissiveFactor, which means black, becomes white.
    """
    limits = _limits(limits)
    _geometry(geometry, limits)
    require(type(material_slot) is int and 0 <= material_slot < len(geometry.materials),
            'MODEL3D_TEXTURE_BINDING', 'Unknown material slot.')
    require(type(texcoord) is int and texcoord in (0, 1), 'MODEL3D_TEXTURE_BINDING', 'Use UV set 0 or 1.')
    require(isinstance(wrap, str) and wrap in WRAP, 'MODEL3D_TEXTURE_BINDING', 'Unsupported wrap mode.',
            expected=list(WRAP))
    require(type(replace) is bool, 'MODEL3D_TEXTURE_BINDING', 'replace must be true or false.')
    receipt = validate_texture(image, role, limits=limits)
    result = deepcopy(geometry)
    material = result.materials[material_slot]
    parts = [mesh for mesh in result.meshes if mesh.material == material_slot]
    # glTF wants UV sets without gaps, so set 1 alone cannot be written.
    missing = [mesh.id for mesh in parts for i in range(texcoord+1) if 'TEXCOORD_'+str(i) not in mesh.attributes]
    require(not missing, 'RIG_TEXTURE_UV', 'A part with this material has no such UV set.', asset=(missing or [None])[0],
            expected=['TEXCOORD_'+str(i) for i in range(texcoord+1)])
    require(role != 'base-color' or not receipt['transparent'] or material.get('alphaMode', 'OPAQUE') != 'OPAQUE',
            'MODEL3D_TEXTURE_ALPHA', 'The picture has transparent pixels, which an OPAQUE material ignores; '
            'give the part a material with alphaMode MASK or BLEND, or remove the transparency.')
    pbr = material.get('pbrMetallicRoughness', {})
    if role == 'emissive':
        factors = dict(emissiveFactor=material.setdefault('emissiveFactor', [1., 1., 1.]))
        hidden = not any(factors['emissiveFactor'])
    elif role == 'base-color':
        factors = dict(baseColorFactor=pbr.get('baseColorFactor', [1., 1., 1., 1.]))
        hidden = not any(factors['baseColorFactor'][:3])
    elif 'metallicRoughnessTexture' in ROLES[role]:
        factors = {key: pbr.get(key, 1.) for key in ('metallicFactor', 'roughnessFactor')}
        hidden = not any(factors.values())
    else:
        factors, hidden = {}, False
    require(not hidden, 'MODEL3D_TEXTURE_BINDING', 'The material multiplies this picture by zero, so it would not show.',
            observed=factors)
    holders = {slot: material.setdefault('pbrMetallicRoughness', {}) if slot in _PBR_SLOTS else material
               for slot in ROLES[role]}
    replaced = {slot: holder.pop(slot) for slot, holder in holders.items() if slot in holder}
    require(replace or not replaced, 'MODEL3D_TEXTURE_BINDING',
            'This material already has such a picture; pass replace=True to take it out.', observed=sorted(replaced))
    _drop_unused(result, {info['index'] for info in replaced.values()})
    # The same bytes are stored once, whatever they are called.
    source = next((i for i, item in enumerate(result.images) if item.data == image.data), len(result.images))
    if source == len(result.images):
        result.images.append(TextureImage(image.name, receipt['mime_type'], image.data))
    encoded = sum(len(item.data) for item in result.images)
    require(encoded <= limits['source_bytes'], 'RIG_LIMIT_TEXTURE', 'The pictures together exceed the size of one model file.',
            expected=limits['source_bytes'], observed=encoded)
    total = 0
    for item in result.images:
        total += _decode_texture(item.data, limits, total)[1]
    texture = dict(source=source)
    if wrap != 'repeat':  # Repeating is what glTF does without a sampler, and OBJ can hold it.
        texture['sampler'] = _slot(result.samplers, dict(wrapS=WRAP[wrap], wrapT=WRAP[wrap]))
    index = _slot(result.textures, texture)
    for slot, holder in holders.items():
        holder[slot] = dict(index=index, texCoord=texcoord)
    validate_geometry(result, limits)
    return result, dict(role=role, material_slot=material_slot, parts=[mesh.id for mesh in parts], texcoord=texcoord,
                        wrap=wrap, factors=deepcopy(factors), replaced=replaced, total_pixels=total, image=receipt)
