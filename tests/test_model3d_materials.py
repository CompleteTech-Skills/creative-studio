"""Plain materials and checked pictures on real parts, written and read back."""
import copy
import hashlib
import io
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from PIL import Image, ImageCms
from model3d_interchange import export_mesh
from model3d_materials import ROLES, WRAP, assign_material, bind_texture, validate_texture
from model3d_primitives import primitive
from rig_errors import RigError
from rig_import import load_character_model
from rig_models import Geometry, Mesh, TextureImage

RIG_GATE = 'interoperability'
RGB = np.random.default_rng(47).integers(0, 255, (5, 7, 3), np.uint8)


def encoded(pixels, fmt='PNG', **options):
    picture = pixels if isinstance(pixels, Image.Image) else Image.fromarray(pixels)
    stream = io.BytesIO()
    picture.save(stream, format=fmt, **options)
    return stream.getvalue()


def texture(data=None, name='paint', mime=None):
    data = encoded(RGB) if data is None else data
    return TextureImage(name, mime or ('image/jpeg' if data[:2] == b'\xff\xd8' else 'image/png'), data)


def chunk(kind, payload):
    return struct.pack('>I', len(payload))+kind+payload+struct.pack('>I', zlib.crc32(kind+payload))


def with_chunk(data, kind, payload):
    """Add a chunk straight after the PNG header."""
    return data[:33]+chunk(kind, payload)+data[33:]


def png16(color, channels, value=None, extra=b''):
    values = np.random.default_rng(16).integers(0, 65535, (3, 5*channels)) if value is None else np.full((3, 5*channels), value)
    rows = b''.join(b'\0'+row.astype('>u2').tobytes() for row in values)
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR', struct.pack('>IIBBBBB', 5, 3, 16, color, 0, 0, 0))+extra
            + chunk(b'IDAT', zlib.compress(rows))+chunk(b'IEND', b''))


def exif(**tags):
    record = Image.Exif()
    if 'orientation' in tags:
        record[0x0112] = tags['orientation']
    if 'color_space' in tags:
        record.get_ifd(0x8769)[0xA001] = tags['color_space']
    return record


def icc(name):
    return ImageCms.ImageCmsProfile(ImageCms.createProfile(name)).tobytes()


def gray_icc(gamma):
    """A small gray monitor profile with one gamma value."""
    white = b'XYZ \0\0\0\0'+struct.pack('>3i', 63190, 65536, 54061)
    curve = b'curv\0\0\0\0'+struct.pack('>IHH', 1, round(gamma*256), 0)
    tags = struct.pack('>I', 2)+b'wtpt'+struct.pack('>II', 156, len(white))+b'kTRC'+struct.pack('>II', 156+len(white), len(curve))
    head = (struct.pack('>I4sI', 156+len(white)+len(curve), b'\0'*4, 0x02100000)+b'mntrGRAYXYZ '+b'\0'*12+b'acsp'
            + b'\0'*28+white[8:]+b'\0'*48)
    return head+tags+white+curve


def scene(uvs=('TEXCOORD_0',)):
    """Two triangles, 'body' and 'tail', that share material 0."""
    meshes = []
    for name, shift in (('body', 0.), ('tail', 4.)):
        mesh = Mesh(name, np.array([[0., 0, 0], [2, 0, 0], [0, 3, 1]])+shift, np.array([[0, 1, 2]]), name=name)
        mesh.attributes = {key: np.array([[0., 0], [1, 0], [0, 1]]) for key in uvs}
        meshes.append(mesh)
    return Geometry(meshes, [dict(name='shared', pbrMetallicRoughness=dict(metallicFactor=0., roughnessFactor=.65))])


def shown(geometry, slot, key):
    """The bytes and wrap mode a viewer would use for one material slot."""
    material = geometry.materials[slot]
    info = material.get(key) or material['pbrMetallicRoughness'][key]
    item = geometry.textures[info['index']]
    sampler = geometry.samplers[item['sampler']] if 'sampler' in item else {}
    return geometry.images[item['source']].data, sampler.get('wrapS', 10497), sampler.get('wrapT', 10497)


class Base(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def refused(self, code, call, *args, **options):
        with self.assertRaises(RigError) as caught:
            call(*args, **options)
        self.assertEqual(caught.exception.report['code'], code, str(caught.exception))
        return caught.exception

    def written(self, geometry, name='out', fmt='glb'):
        export_mesh(geometry, self.root/name, format=fmt)
        return self.root/name/('model.'+fmt)


class MaterialTests(Base):
    def test_only_the_named_part_changes_and_the_input_stays(self):
        geometry = scene()
        before = copy.deepcopy(geometry)
        red = dict(name='red', pbrMetallicRoughness=dict(baseColorFactor=[1., 0., 0., 1.], metallicFactor=0.,
                   roughnessFactor=.5), emissiveFactor=[0., .5, 0.], doubleSided=True)
        result = assign_material(geometry, ['tail'], red)
        self.assertEqual([mesh.material for mesh in result.meshes], [0, 1])
        self.assertEqual(result.materials, [before.materials[0], red])
        self.assertEqual((geometry.materials, [mesh.material for mesh in geometry.meshes]), (before.materials, [0, 0]))
        red['pbrMetallicRoughness']['baseColorFactor'][0] = .2
        self.assertEqual(result.materials[1]['pbrMetallicRoughness']['baseColorFactor'][0], 1.)
        read = load_character_model(self.written(result)).geometry
        self.assertEqual(read.materials[read.by_id()['tail'].material], result.materials[1])

    def test_an_equal_material_is_used_again(self):
        geometry = assign_material(scene(), ['tail'], dict(name='red'))
        geometry = assign_material(geometry, ('body',), dict(name='red'))
        self.assertEqual([mesh.material for mesh in geometry.meshes], [1, 1])
        self.assertEqual(len(geometry.materials), 2)

    def test_transparent_materials(self):
        for material in (dict(alphaMode='MASK', alphaCutoff=.3), dict(alphaMode='BLEND', pbrMetallicRoughness=dict(baseColorFactor=[1, 1, 1, .5]))):
            self.assertEqual(assign_material(scene(), ['body'], material).materials[1], material)

    def test_parts_must_exist_once(self):
        for parts in ('body', [], None, ['head'], ['body', 'body'], [['body']], [5]):
            with self.subTest(parts=parts):
                self.refused('MODEL3D_MATERIAL_PART', assign_material, scene(), parts, {})

    def test_materials_that_glTF_would_reject_or_ignore(self):
        for material in (None, [], dict(pbrMetallicRoughness=[]), dict(name=None), dict(name=5), dict(name=''),
                         dict(name=' red'), dict(name='re\nd'), dict(name='r\ud800'), dict(name='r'*257), {5: 1},
                         dict(shine=1), dict(pbrMetallicRoughness=dict(shine=1)), dict(extras={}),
                         dict(normalTexture=dict(index=0)), dict(extensions=dict(KHR_materials_unlit={})),
                         dict(alphaCutoff=.5), dict(alphaCutoff=.5, alphaMode='BLEND'),
                         dict(pbrMetallicRoughness=dict(baseColorFactor=[1, 1, 1, .5]))):
            with self.subTest(material=material):
                self.refused('MODEL3D_MATERIAL_PARAMETER', assign_material, scene(), ['body'], material)
        for material in (dict(alphaMode='GLASS'), dict(alphaMode=['MASK']), dict(emissiveFactor=[2, 0, 0]),
                         dict(emissiveFactor=[10**400, 0, 0]), dict(doubleSided=1),
                         dict(pbrMetallicRoughness=dict(baseColorFactor=np.ones(4)))):
            with self.subTest(material=material):
                self.refused('RIG_MATERIAL', assign_material, scene(), ['body'], material)

    def test_geometry_and_limits_are_checked_in_both_calls(self):
        for call in (lambda geometry, **options: assign_material(geometry, ['body'], {}, **options),
                     lambda geometry, **options: bind_texture(geometry, 0, texture(), **options)):
            self.refused('MODEL3D_MATERIAL_PARAMETER', call, None)
            for wrong in (5, TextureImage('x', 'image/png', 'text')):
                geometry = scene()
                geometry.images = [wrong]
                self.refused('MODEL3D_MATERIAL_PARAMETER', call, geometry)
            for limits in ([], 5, 'x'):
                self.refused('MODEL3D_MATERIAL_LIMIT', call, scene(), limits=limits)
            self.refused('RIG_SCHEMA', call, scene(), limits=dict(memory='x'))
            self.refused('RIG_LIMIT_VERTICES', call, scene(), limits=dict(vertices=5))
            geometry = scene()
            geometry.materials = ['paint']
            self.refused('RIG_MATERIAL', call, geometry)
        self.refused('MODEL3D_MATERIAL_LIMIT', validate_texture, texture(), limits=[])


class PictureTests(Base):
    def test_report_describes_the_exact_bytes(self):
        data = encoded(RGB)
        self.assertEqual(validate_texture(texture(data)), dict(mime_type='image/png', width=7, height=5, pixels=35,
                         sha256=hashlib.sha256(data).hexdigest(), transparent=False))

    def test_usual_kinds_of_pictures_pass_and_keep_their_bytes(self):
        color = Image.fromarray(RGB)
        kinds = dict(one_pixel=encoded(RGB[:1, :1]), gray=encoded(RGB[..., 0]), gray_alpha=encoded(color.convert('LA')),
                     alpha=encoded(color.convert('RGBA')), palette=encoded(color.convert('P')), bits=encoded(color.convert('1')),
                     gray16=png16(0, 1), color16=png16(2, 3), gray_alpha16=png16(4, 2, 65535), alpha16=png16(6, 4, 65535),
                     jpeg=encoded(color, 'JPEG'), gray_jpeg=encoded(RGB[..., 0], 'JPEG'))
        for name, data in kinds.items():
            with self.subTest(name):
                result, report = bind_texture(scene(), 0, texture(data))
                self.assertFalse(report['image']['transparent'])
                read = load_character_model(self.written(result, name)).geometry
                self.assertEqual(shown(read, 0, 'baseColorTexture')[0], data)

    def test_transparency_is_found_in_every_kind(self):
        color = Image.fromarray(RGB)
        holes = np.dstack([RGB, RGB[..., 0]])
        first = tuple(int(v) for v in RGB[0, 0])
        key16 = struct.pack('>H', 0x1234)
        kinds = dict(alpha=(encoded(holes), True), gray_alpha=(encoded(Image.fromarray(holes).convert('LA')), True),
                     color_key=(encoded(color, transparency=first), True),
                     unused_key=(encoded(np.zeros((2, 2, 3), np.uint8), transparency=(9, 9, 9)), False),
                     gray_key=(encoded(RGB[..., 0], transparency=first[0]), True),
                     palette=(encoded(color.quantize(4), transparency=0), True),
                     alpha16=(png16(6, 4), True),
                     gray16_key=(png16(0, 1, 0x1234, chunk(b'tRNS', key16)), True),
                     gray16_unused=(png16(0, 1, 0x4321, chunk(b'tRNS', key16)), False),
                     color16_key=(png16(2, 3, 0x1234, chunk(b'tRNS', key16*3)), True),
                     color16_unused=(png16(2, 3, 0x4321, chunk(b'tRNS', key16*3)), False))
        for name, (data, expected) in kinds.items():
            with self.subTest(name):
                self.assertIs(validate_texture(texture(data))['transparent'], expected)

    def test_transparent_color_needs_a_material_that_uses_it(self):
        holes = texture(encoded(np.dstack([RGB, RGB[..., 0]])))
        self.refused('MODEL3D_TEXTURE_ALPHA', bind_texture, scene(), 0, holes)
        for mode in ('MASK', 'BLEND'):
            geometry = assign_material(scene(), ['body'], dict(alphaMode=mode))
            self.assertTrue(bind_texture(geometry, 1, holes)[1]['image']['transparent'])
        for role in set(ROLES)-{'base-color'}:  # glTF defines that these ignore alpha.
            bind_texture(scene(), 0, holes, role)

    def test_color_pictures_must_be_srgb(self):
        plain, jpeg = encoded(RGB), Image.fromarray(RGB)
        srgb = [31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000]
        adobe = [31270, 32900, 64000, 33000, 21000, 71000, 15000, 6000]
        gamma, primaries = lambda v: struct.pack('>I', v), lambda v: struct.pack('>8I', *v)
        wide = icc('LAB')
        good = dict(tag=with_chunk(plain, b'sRGB', b'\0'), gamma=with_chunk(plain, b'gAMA', gamma(45455)),
                    primaries=with_chunk(plain, b'cHRM', primaries(srgb)), profile=encoded(jpeg, icc_profile=icc('sRGB')),
                    cicp=with_chunk(plain, b'cICP', bytes([1, 13, 0, 1])),
                    tag_wins=with_chunk(with_chunk(plain, b'gAMA', gamma(100000)), b'sRGB', b'\0'),
                    jpeg_profile=encoded(jpeg, 'JPEG', icc_profile=icc('sRGB')),
                    exif=encoded(jpeg, 'JPEG', exif=exif(color_space=1)),
                    broken_exif=encoded(jpeg, 'JPEG', exif=b'Exif\0\0junkjunk'))
        bad = dict(linear=with_chunk(plain, b'gAMA', gamma(100000)), adobe=with_chunk(plain, b'cHRM', primaries(adobe)),
                   long=with_chunk(plain, b'cHRM', primaries(srgb)+b'1234'), hdr=with_chunk(plain, b'cICP', bytes([9, 16, 0, 1])),
                   profile=encoded(jpeg, icc_profile=wide), junk_profile=encoded(jpeg, icc_profile=b'junk'*50),
                   unreadable_profile=with_chunk(plain, b'iCCP', b'x\0\0junk'),
                   profile_wins=encoded(jpeg, icc_profile=wide)[:33]+chunk(b'sRGB', b'\0')+encoded(jpeg, icc_profile=wide)[33:],
                   color_profile_on_gray=encoded(RGB[..., 0], icc_profile=icc('sRGB')),
                   jpeg_profile=encoded(jpeg, 'JPEG', icc_profile=wide),
                   adobe_exif=encoded(jpeg, 'JPEG', exif=exif(color_space=2)),
                   uncalibrated=encoded(jpeg, 'JPEG', exif=exif(color_space=0xFFFF)))
        for name, data in good.items():
            for role in ('base-color', 'emissive'):
                with self.subTest(name, role=role):
                    validate_texture(texture(data), role)
        for name, data in bad.items():
            for role in ('base-color', 'emissive'):
                with self.subTest(name, role=role):
                    self.refused('MODEL3D_TEXTURE_COLOR', validate_texture, texture(data), role)
        validate_texture(texture(bad['linear']), 'orm')  # Data maps are plain numbers.

    def test_a_matrix_profile_is_judged_by_its_colors(self):
        """Swap the red and blue columns of the sRGB profile: well formed, same size, other colors."""
        profile = bytearray(icc('sRGB'))
        entries = {bytes(profile[i:i+4]): i for i in range(132, 132+12*struct.unpack_from('>I', profile, 128)[0], 12)}
        profile[entries[b'rXYZ']:entries[b'rXYZ']+4], profile[entries[b'bXYZ']:entries[b'bXYZ']+4] = b'bXYZ', b'rXYZ'
        data = encoded(Image.fromarray(RGB), icc_profile=bytes(profile))
        self.refused('MODEL3D_TEXTURE_COLOR', validate_texture, texture(data))

    def test_gray_profiles(self):
        compressed = {gamma: b'gray\0\0'+zlib.compress(gray_icc(gamma)) for gamma in (2.2, 1.)}
        for name, data in dict(gray=encoded(RGB[..., 0]), alpha=encoded(Image.fromarray(RGB).convert('LA')),
                               bits=encoded(Image.fromarray(RGB).convert('1')), gray16=png16(0, 1)).items():
            with self.subTest(name):
                validate_texture(texture(with_chunk(data, b'iCCP', compressed[2.2])))
                self.refused('MODEL3D_TEXTURE_COLOR', validate_texture, texture(with_chunk(data, b'iCCP', compressed[1.])))

    def test_cmyk_and_turned_pictures(self):
        color = Image.fromarray(RGB)
        for role in ('base-color', 'orm'):
            self.refused('MODEL3D_TEXTURE_COLOR', validate_texture, texture(encoded(color.convert('CMYK'), 'JPEG')), role)
            for fmt in ('PNG', 'JPEG'):
                self.refused('MODEL3D_TEXTURE_IMAGE', validate_texture,
                             texture(encoded(color, fmt, exif=exif(orientation=6))), role)
        validate_texture(texture(encoded(color, 'JPEG', exif=exif(orientation=1))))

    def test_gray_pictures_are_not_normal_or_packed_maps(self):
        gray_rgb = np.repeat(RGB[..., :1], 3, -1)
        for data in (encoded(RGB[..., 0]), encoded(gray_rgb), png16(0, 1), encoded(Image.fromarray(RGB).convert('LA'))):
            for role in ('normal', 'metallic-roughness', 'orm'):
                self.refused('MODEL3D_TEXTURE_COLOR', validate_texture, texture(data), role)
            validate_texture(texture(data), 'occlusion')
        for data in (encoded(np.full((2, 2, 3), 255, np.uint8)), png16(0, 1, 65535)):
            validate_texture(texture(data), 'orm')
            self.refused('MODEL3D_TEXTURE_COLOR', validate_texture, texture(data), 'normal')
        flat = np.zeros((2, 2, 3), np.uint8)+np.array([128, 128, 255], np.uint8)
        validate_texture(texture(encoded(flat)), 'normal')

    def test_pictures_that_are_not_what_they_say(self):
        good = encoded(RGB)
        for image in (None, good, TextureImage('x', 'image/png', bytearray(good)), texture(b'', mime='image/png'),
                      texture(good, mime='image/jpeg'), texture(good, mime=5)):
            self.refused('MODEL3D_TEXTURE_IMAGE', validate_texture, image)
        for name in (None, 5, '', ' x', 'a\0', 'a\ud800', 'a'*257):
            with self.subTest(name=name):
                self.refused('MODEL3D_TEXTURE_IMAGE', validate_texture, texture(good, name=name))
        validate_texture(texture(good, name='Körper 1'))
        self.refused('RIG_TEXTURE_DECODE', validate_texture, texture(good[:-20]))
        self.refused('RIG_TEXTURE_DECODE', validate_texture, texture(b'junk', mime='image/png'))
        self.refused('RIG_TEXTURE_FORMAT', validate_texture, texture(encoded(RGB, 'WEBP'), mime='image/png'))
        for role in (None, 'albedo', ['orm'], {}):
            self.refused('MODEL3D_TEXTURE_BINDING', validate_texture, texture(good), role)
        for count in (-1, 1., True, None):
            self.refused('MODEL3D_TEXTURE_IMAGE', validate_texture, texture(good), total_pixels=count)

    def test_size_limits(self):
        def blank(width, height):
            return texture(encoded(Image.new('RGB', (width, height), (1, 2, 3)), compress_level=1))
        self.assertEqual(validate_texture(blank(16384, 1))['width'], 16384)
        for width, height in ((16385, 1), (1, 16385), (4097, 4096), (12000, 12000)):
            self.refused('RIG_LIMIT_TEXTURE', validate_texture, blank(width, height))
        image = texture()
        self.refused('RIG_LIMIT_TEXTURE', validate_texture, image, limits=dict(source_bytes=len(image.data)-1))
        self.refused('RIG_LIMIT_TEXTURE', validate_texture, image, limits=dict(memory_bytes=35*32-1))
        validate_texture(image, limits=dict(memory_bytes=35*32))
        self.refused('RIG_LIMIT_TEXTURE', validate_texture, image, limits=dict(memory_bytes=35*32), total_pixels=1)


class BindingTests(Base):
    def test_every_role_reaches_the_file_and_comes_back(self):
        for role, slots in ROLES.items():
            for wrap, mode in WRAP.items():
                for fmt in ('glb', 'gltf'):
                    with self.subTest(role, wrap=wrap, fmt=fmt):
                        image = texture()
                        result, report = bind_texture(scene(), 0, image, role, wrap=wrap)
                        read = load_character_model(self.written(result, '-'.join((role, wrap, fmt)), fmt)).geometry
                        for slot in slots:
                            self.assertEqual(shown(read, 0, slot), (image.data, mode, mode))
                        self.assertEqual(read.materials, result.materials)
                        self.assertEqual((len(read.textures), len(read.images), len(read.samplers)),
                                         (1, 1, 0 if wrap == 'repeat' else 1))
                        self.assertEqual((report['role'], report['wrap'], report['texcoord'], report['material_slot'],
                                          report['parts'], report['replaced'], report['total_pixels'], report['image']),
                                         (role, wrap, 0, 0, ['body', 'tail'], {}, 35, validate_texture(image, role)))

    def test_input_stays_as_it_was(self):
        geometry, _ = bind_texture(scene(), 0, texture(), wrap='clamp')
        before = copy.deepcopy(geometry)
        bind_texture(geometry, 0, texture(encoded(RGB[:3])), replace=True)
        bind_texture(geometry, 0, texture(encoded(RGB[:3])), 'emissive')
        for key in ('materials', 'images', 'textures', 'samplers'):
            self.assertEqual(getattr(geometry, key), getattr(before, key))

    def test_uv_sets(self):
        both = scene(('TEXCOORD_0', 'TEXCOORD_1'))
        result, report = bind_texture(both, 0, texture(), texcoord=1)
        self.assertEqual(result.materials[0]['pbrMetallicRoughness']['baseColorTexture'], dict(index=0, texCoord=1))
        self.assertEqual(report['texcoord'], 1)
        self.written(result)
        self.refused('RIG_TEXTURE_UV', bind_texture, scene(()), 0, texture())
        self.refused('RIG_TEXTURE_UV', bind_texture, scene(), 0, texture(), texcoord=1)
        self.refused('RIG_TEXTURE_UV', bind_texture, scene(('TEXCOORD_1',)), 0, texture(), texcoord=1)
        one = scene()
        del one.meshes[1].attributes['TEXCOORD_0']
        self.assertEqual(self.refused('RIG_TEXTURE_UV', bind_texture, one, 0, texture()).report['asset'], 'tail')
        one = assign_material(one, ['tail'], dict(name='plain'))
        self.assertEqual(bind_texture(one, 0, texture())[1]['parts'], ['body'])

    def test_arguments(self):
        for slot in (-1, 1, '0', True, None):
            self.refused('MODEL3D_TEXTURE_BINDING', bind_texture, scene(), slot, texture())
        for options in (dict(texcoord=2), dict(texcoord=True), dict(texcoord=None), dict(wrap='tile'), dict(wrap=[1]),
                        dict(replace=1), dict(role='albedo')):
            with self.subTest(options):
                self.refused('MODEL3D_TEXTURE_BINDING', bind_texture, scene(('TEXCOORD_0', 'TEXCOORD_1')), 0, texture(), **options)

    def test_values_that_multiply_the_picture(self):
        def factors(role, **material):
            geometry = assign_material(scene(), ['body'], material)
            result, report = bind_texture(geometry, 1, texture(), role)
            return result.materials[1], report['factors']
        material, reported = factors('emissive')
        self.assertEqual((material['emissiveFactor'], reported), ([1., 1., 1.], dict(emissiveFactor=[1., 1., 1.])))
        material, reported = factors('emissive', emissiveFactor=[0, .5, 0])
        self.assertEqual((material['emissiveFactor'], reported), ([0, .5, 0], dict(emissiveFactor=[0, .5, 0])))
        self.assertEqual(factors('base-color')[1], dict(baseColorFactor=[1., 1., 1., 1.]))
        self.assertEqual(factors('base-color', pbrMetallicRoughness=dict(baseColorFactor=[0, 0, .5, 1]))[1],
                         dict(baseColorFactor=[0, 0, .5, 1]))
        self.assertEqual(factors('orm', pbrMetallicRoughness=dict(metallicFactor=0))[1], dict(metallicFactor=0, roughnessFactor=1.))
        self.assertEqual(factors('metallic-roughness', pbrMetallicRoughness=dict(roughnessFactor=0))[1],
                         dict(metallicFactor=1., roughnessFactor=0))
        self.assertEqual((factors('normal')[1], factors('occlusion')[1]), ({}, {}))
        geometry, report = bind_texture(scene(), 0, texture(), 'emissive')
        report['factors']['emissiveFactor'][0] = 0.
        self.assertEqual(geometry.materials[0]['emissiveFactor'], [1., 1., 1.])
        for role, material in (('emissive', dict(emissiveFactor=[0, 0, 0])),
                               ('base-color', dict(pbrMetallicRoughness=dict(baseColorFactor=[0, 0, 0, 1]))),
                               ('orm', dict(pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=0)))):
            self.refused('MODEL3D_TEXTURE_BINDING', factors, role, **material)

    def test_replacing_removes_only_what_nothing_else_uses(self):
        old, shared, new = (texture(encoded(RGB[:n]), str(n)) for n in (2, 3, 4))
        geometry = assign_material(scene(), ['tail'], dict(name='tail'))
        geometry, _ = bind_texture(geometry, 0, old, wrap='clamp')
        geometry, _ = bind_texture(geometry, 0, shared, 'emissive', wrap='mirror')
        geometry, _ = bind_texture(geometry, 1, shared, 'base-color', wrap='mirror')
        self.assertEqual((len(geometry.images), len(geometry.textures), len(geometry.samplers)), (2, 2, 2))
        self.refused('MODEL3D_TEXTURE_BINDING', bind_texture, geometry, 0, new)
        geometry.materials[0]['pbrMetallicRoughness']['baseColorTexture']['extensions'] = {'KHR_texture_transform': {'scale': [2, 2]}}
        result, report = bind_texture(geometry, 0, new, replace=True)
        self.assertEqual(report['replaced'], {'baseColorTexture': dict(index=0, texCoord=0,
                         extensions={'KHR_texture_transform': {'scale': [2, 2]}})})
        self.assertEqual([image.name for image in result.images], ['3', '4'])
        self.assertEqual((len(result.textures), len(result.samplers)), (2, 1))
        self.assertEqual(shown(result, 0, 'baseColorTexture'), (new.data, 10497, 10497))
        self.assertEqual(shown(result, 0, 'emissiveTexture'), (shared.data, 33648, 33648))
        self.assertEqual(shown(result, 1, 'baseColorTexture'), (shared.data, 33648, 33648))
        result, report = bind_texture(result, 0, new, 'emissive', replace=True)  # 'tail' still shows the shared one.
        self.assertEqual(shown(result, 1, 'baseColorTexture')[0], shared.data)
        self.assertEqual((len(result.images), len(result.textures)), (2, 2))

    def test_replacing_two_maps_with_one_and_pictures_used_by_extensions(self):
        geometry = scene()
        geometry.images, geometry.textures = [texture(encoded(RGB[:2]), 'coat')], [dict(source=0)]
        geometry.extensions_used = ['KHR_materials_clearcoat']
        geometry.materials[0]['extensions'] = {'KHR_materials_clearcoat': {'clearcoatTexture': {'index': 0}}}
        geometry.materials[0]['extensions']['TEST_other'] = unknown = {
            'aTexture': 5, 'bTexture': {'index': 'x'}, 'setting': {'index': 9}, 'cTexture': {'index': 0}}
        geometry.materials[0]['extras'] = {'noteTexture': {'index': 9}}
        geometry, _ = bind_texture(geometry, 0, texture(encoded(RGB[:3])), 'occlusion')
        geometry, _ = bind_texture(geometry, 0, texture(encoded(RGB[:4])), 'metallic-roughness')
        geometry, _ = bind_texture(geometry, 0, texture(encoded(RGB[:2])), 'base-color')
        packed = texture()
        result, report = bind_texture(geometry, 0, packed, 'orm', replace=True)
        self.assertEqual(set(report['replaced']), {'occlusionTexture', 'metallicRoughnessTexture'})
        self.assertEqual([image.data for image in result.images], [encoded(RGB[:2]), packed.data])
        self.assertEqual(result.materials[0]['occlusionTexture'], result.materials[0]['pbrMetallicRoughness']['metallicRoughnessTexture'])
        result, _ = bind_texture(result, 0, texture(encoded(RGB[:1])), replace=True)
        self.assertEqual(result.materials[0]['extensions']['KHR_materials_clearcoat']['clearcoatTexture'], {'index': 0})
        self.assertEqual(result.materials[0]['extensions']['TEST_other'], unknown)
        self.assertEqual(result.materials[0]['extras'], {'noteTexture': {'index': 9}})
        self.assertEqual(result.images[0].name, 'coat')

    def test_the_same_picture_is_stored_once(self):
        geometry, _ = bind_texture(scene(), 0, texture(name='first'))
        geometry, report = bind_texture(geometry, 0, texture(name='second'), 'emissive')
        self.assertEqual(([image.name for image in geometry.images], len(geometry.textures), report['total_pixels']), (['first'], 1, 35))

    def test_pictures_share_one_budget(self):
        first, second = texture(), texture(encoded(RGB[:4]))
        geometry, _ = bind_texture(scene(), 0, first)
        self.assertEqual(bind_texture(geometry, 0, second, 'emissive')[1]['total_pixels'], 63)
        big = [texture(encoded(Image.new('RGB', (100+i, 100), (i, 2, 3)))) for i in range(2)]
        geometry, _ = bind_texture(scene(), 0, big[0])
        room = (100*100+101*100)*32
        bind_texture(geometry, 0, big[1], 'emissive', limits=dict(memory_bytes=room))
        self.refused('RIG_LIMIT_TEXTURE', bind_texture, geometry, 0, big[1], 'emissive', limits=dict(memory_bytes=room-1))
        bytes_ = sum(len(image.data) for image in big)
        bind_texture(geometry, 0, big[1], 'emissive', limits=dict(source_bytes=bytes_))
        self.refused('RIG_LIMIT_TEXTURE', bind_texture, geometry, 0, big[1], 'emissive', limits=dict(source_bytes=bytes_-1))
        # The mesh arrays and the encoded pictures share memory_bytes too.
        self.refused('RIG_LIMIT_MEMORY', bind_texture, scene(), 0, first, limits=dict(memory_bytes=1152))
        geometry.images[0] = TextureImage('broken', 'image/png', b'junk')
        self.refused('RIG_TEXTURE_DECODE', bind_texture, geometry, 0, big[1], 'emissive')

    def test_obj_holds_a_repeated_base_color(self):
        geometry, _ = bind_texture(scene(), 0, texture())
        read = load_character_model(self.written(geometry, fmt='obj')).geometry
        self.assertEqual(read.images[0].data, texture().data)
        geometry, _ = bind_texture(scene(), 0, texture(), wrap='clamp')
        self.refused('MODEL3D_EXPORT_LOSS', export_mesh, geometry, self.root/'clamped', format='obj')

    def test_a_built_in_shape_without_uvs(self):
        self.refused('RIG_TEXTURE_UV', bind_texture, primitive('box').geometry(), 0, texture())


@unittest.skipUnless(os.environ.get('HATCH_RIG_INTEROP_TEST') == '1',
                     'Enable HATCH_RIG_INTEROP_TEST=1 for independent optional validators.')
class KhronosTests(Base):
    def test_the_pinned_validator_finds_no_error(self):
        from rig_interop import validate_gltf
        color = Image.fromarray(RGB)
        pictures = dict(odd=encoded(RGB), palette=encoded(color.convert('P')), color16=png16(2, 3), alpha16=png16(6, 4),
                        jpeg=encoded(color, 'JPEG'), gray=encoded(RGB[..., 0]), gray16=png16(0, 1),
                        profile=encoded(color, icc_profile=icc('sRGB')))
        for name, data in pictures.items():
            geometry = scene(('TEXCOORD_0', 'TEXCOORD_1'))
            geometry = assign_material(geometry, ['tail'], dict(name='glass', alphaMode='BLEND'))
            roles = ('base-color', 'emissive', 'occlusion') if 'gray' in name else ROLES
            for i, role in enumerate(roles):
                for texcoord in (0, 1):
                    geometry, _ = bind_texture(geometry, 1, texture(data), role, texcoord=texcoord,
                                               wrap=list(WRAP)[i % 3], replace=True)
            for fmt in ('glb', 'gltf'):
                with self.subTest(name, fmt=fmt):
                    result = validate_gltf(self.written(geometry, name+fmt, fmt))
                    self.assertEqual(result['issues']['numErrors'], 0, result['issues'])


if __name__ == '__main__':
    unittest.main()
