"""material3d records exported as extended glTF materials, and refusal of what glTF cannot store."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
from lookdev_blender import gltf_material, material_plan
from lookdev_contracts import Registry, canonical_bytes, default_surface
from lookdev_gltf_pbr import apply_materials, check_extensions
from model3d_interchange import export_mesh
from rig_errors import RigError
from rig_gltf import export_geometry, export_gltf, read_gltf
from rig_import import load_character_model
from rig_interop import validate_gltf
from rig_models import Geometry, Mesh, TextureImage
from rig_test_helpers import fixture

# The interoperability job sets the flag, so a missing validator fails there. Elsewhere every
# test still checks the written file, and adds the Khronos validator when it is installed.
KHRONOS = os.environ.get('HATCH_RIG_INTEROP_TEST') == '1' or bool(
    shutil.which('node') and (ROOT / 'tools/rig/node_modules/gltf-validator').is_dir())
EXAMPLES = ROOT / 'examples/lookdev-contracts'
MATERIAL = json.loads((EXAMPLES / 'ceramic.json').read_text(encoding='utf-8'))
TEXTURE = json.loads((EXAMPLES / 'albedo.json').read_text(encoding='utf-8'))
COLOR_ROLES = {'base_color': 'base-color', 'emission': 'emission', 'sheen_color': 'sheen-color'}


def png(*pixels, mode='RGBA'):
    """A 2x2 image that repeats these pixels."""
    image = Image.new(mode, (2, 2))
    image.putdata([pixels[i % len(pixels)] for i in range(4)])
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    return stream.getvalue()


PACKED = png((255, 90, 200, 40), (10, 30, 60, 250))


class Library:
    """One material and its textures, as the exact bytes that a Registry verifies."""

    def __init__(self, **surface):
        self.material = deepcopy(MATERIAL)
        self.material['surface'].update(surface)
        self.entries, self.payloads = {}, {}

    def texture(self, slot, data=PACKED, **changes):
        role = COLOR_ROLES.get(slot, slot.replace('_', '-'))
        record, path = deepcopy(TEXTURE), 'images/' + hashlib.sha256(data).hexdigest()[:8] + '.img'
        with Image.open(io.BytesIO(data)) as image:
            record.update(width=image.width, height=image.height, channels=len(image.getbands()))
        record.update(id=slot.replace('_', '-') + '-map', role=role, encoding='srgb' if slot in COLOR_ROLES else 'data',
                      normal_orientation='opengl-positive-y' if role == 'normal' else 'not-applicable',
                      file=dict(path=path, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        record.update(changes)
        self.payloads[path] = data
        payload = canonical_bytes(record)
        self.entries[record['id'] + '.json'] = payload
        reference = dict(id=record['id'], version=record['version'], kind='texture3d', path=record['id'] + '.json',
                         sha256=hashlib.sha256(payload).hexdigest())
        self.material['dependencies'].append(reference)
        return reference

    def slot(self, name, channels, data=PACKED, *, strength=1, texcoord=0, scale=(1, 1, 1), offset=(0, 0, 0), rotation=0,
             **changes):
        self.material['texture_slots'][name] = dict(
            texture=self.texture(name, data, **changes), channels=channels, strength=strength, texcoord=texcoord,
            scale=list(scale), offset=list(offset), rotation_radians=rotation)
        return self

    def registry(self):
        registry = Registry([('material.json', canonical_bytes(self.material)), *self.entries.items()], payloads=self.payloads)
        return registry, registry.reference(self.material['id'], self.material['version'])

    def apply(self, geometry=None, **options):
        registry, reference = self.registry()
        return apply_materials(geometry or triangle(), registry, {0: reference}, self.payloads, **options)

    def exported(self, **options):
        return self.apply(**options)[0].materials[0]


def triangle(*attributes, material=None):
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    known = {'NORMAL': np.tile([0., 0., 1.], (3, 1)), 'TANGENT': np.tile([1., 0., 0., 1.], (3, 1)),
             'TEXCOORD_0': points[:, :2], 'TEXCOORD_1': points[:, :2]}
    mesh = Mesh('part', points, np.array([[0, 1, 2]]), material=0, name='Part',
                attributes={name: known[name] for name in attributes or known})
    return Geometry([mesh], [material or dict(name='Before', pbrMetallicRoughness=dict(roughnessFactor=.3))])


class GltfPbrTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def written(self, geometry):
        """Export strictly as GLB and glTF; return the document after independent validation."""
        for kind in ('gltf', 'glb'):
            folder = self.root / (kind + str(len(list(self.root.iterdir()))))
            export_mesh(geometry, folder, format=kind, extensions=True)
            if KHRONOS:
                report = validate_gltf(folder / ('model.' + kind))
                messages = [item for item in report['issues']['messages'] if item['severity'] < 2]
                self.assertEqual((report['ok'], messages), (True, []))
        document = read_gltf(folder / 'model.glb').json
        self.assertEqual(document['materials'], geometry.materials)
        self.assertNotIn('extensionsRequired', document)
        return document

    def refuses(self, action, code='LOOKDEV_GLTF_PBR', text=''):
        with self.assertRaises(RigError) as caught:
            action()
        self.assertEqual(caught.exception.report['code'], code, caught.exception)
        self.assertIn(text, str(caught.exception))
        self.assertNotIn(str(self.root), json.dumps(caught.exception.report))

    def test_every_extension_keeps_its_values(self):
        geometry, report = Library(
            ior=1.45, specular=dict(strength=.5, color=[1, .5, .25]), transmission=.75,
            volume=dict(thickness_meters=.02, attenuation_distance_meters=.1, attenuation_color=[1, .5, .2]),
            clearcoat=dict(weight=.5, roughness=.25), sheen=dict(weight=.5, color=[1, .5, .25], roughness=.75),
            anisotropy=dict(strength=.6, direction=[0, 1], rotation_radians=.25),
            iridescence=dict(weight=.9, ior=1.3, thickness_min_nanometers=350, thickness_max_nanometers=350),
            emission=dict(color=[1, .5, 0], strength_watts_per_square_meter=4)).apply()
        extensions = geometry.materials[0]['extensions']
        self.assertAlmostEqual(extensions['KHR_materials_anisotropy'].pop('anisotropyRotation'), np.pi / 2 + .25)
        self.assertEqual(extensions, {
            'KHR_materials_ior': {'ior': 1.45},
            'KHR_materials_specular': {'specularFactor': .5, 'specularColorFactor': [1, .5, .25]},
            'KHR_materials_transmission': {'transmissionFactor': .75},
            'KHR_materials_volume': {'thicknessFactor': .02, 'attenuationDistance': .1, 'attenuationColor': [1, .5, .2]},
            'KHR_materials_clearcoat': {'clearcoatFactor': .5, 'clearcoatRoughnessFactor': .25},
            'KHR_materials_sheen': {'sheenColorFactor': [.5, .25, .125], 'sheenRoughnessFactor': .75},
            'KHR_materials_anisotropy': {'anisotropyStrength': .6},
            'KHR_materials_iridescence': {'iridescenceFactor': .9, 'iridescenceIor': 1.3, 'iridescenceThicknessMaximum': 350},
            'KHR_materials_emissive_strength': {'emissiveStrength': 4}})
        self.assertEqual(geometry.materials[0]['emissiveFactor'], [1, .5, 0])
        self.assertEqual(report['extensions'], sorted(extensions))
        self.assertEqual(report['materials'][0]['unused_slots'], [])
        self.assertEqual(self.written(geometry)['extensionsUsed'], sorted(extensions))

    def test_core_materials_stay_core_and_byte_identical(self):
        geometry, report = Library(**default_surface()).apply()
        self.assertFalse({'extensions', 'alphaCutoff'} & set(geometry.materials[0]))
        self.assertEqual((geometry.extensions_used, report['extensions']), ([], []))
        for name, value in (('ours', geometry), ('plain', triangle()), ('rig', fixture(self.root).geometry)):
            with self.subTest(name):
                files = [self.root / (name + str(flag) + '.glb') for flag in (False, True)]
                for path, flag in zip(files, (False, True)):
                    export_geometry(value, path, extensions=flag)
                self.assertEqual(files[0].read_bytes(), files[1].read_bytes())
                self.assertNotIn('extensionsUsed', read_gltf(files[0]).json)

    def test_only_values_with_an_effect_write_an_extension(self):
        white = [1, 1, 1]
        volume = dict(thickness_meters=0, attenuation_distance_meters=1, attenuation_color=white)
        film = dict(weight=0, ior=1.3, thickness_min_nanometers=100, thickness_max_nanometers=400)
        for label, surface, expected in (
                ('strength', dict(specular=dict(strength=.5, color=white)), ['KHR_materials_specular']),
                ('color', dict(specular=dict(strength=1, color=[1, 1, .5])), ['KHR_materials_specular']),
                ('thin glass', dict(transmission=1, volume=volume), ['KHR_materials_transmission']),
                ('black sheen', dict(sheen=dict(weight=1, color=[0, 0, 0], roughness=1)), []),
                ('black light', dict(emission=dict(color=[0, 0, 0], strength_watts_per_square_meter=3)), []),
                ('plain light', dict(emission=dict(color=white, strength_watts_per_square_meter=1)), []),
                ('no film', dict(iridescence=film), [])):
            with self.subTest(label):
                geometry, report = Library(**surface).apply()
                self.assertEqual(report['extensions'], expected)
                self.assertEqual(geometry.materials[0].get('emissiveFactor'), white if label == 'plain light' else None)
                self.written(geometry)

    def test_every_map_reaches_its_gltf_texture(self):
        base = png((200, 100, 50, 255), (100, 100, 100, 128))
        straight = png((255, 128, 30, 255), (255, 128, 200, 255))
        library = Library(
            base_color=[1, .5, .5, .8], opacity=.5, alpha_mode='MASK', alpha_cutoff=.3, metallic=1, roughness=.8,
            transmission=.5, clearcoat=dict(weight=1, roughness=.5), sheen=dict(weight=1, color=[1, 1, 1], roughness=1),
            volume=dict(thickness_meters=2, attenuation_distance_meters=1, attenuation_color=[1, 1, 1]),
            anisotropy=dict(strength=1, direction=[1, 0], rotation_radians=0),
            iridescence=dict(weight=1, ior=1.3, thickness_min_nanometers=300, thickness_max_nanometers=300),
            emission=dict(color=[1, 1, 1], strength_watts_per_square_meter=2))
        library.material['surface']['clearcoat']['normal'] = dict(
            texture=library.texture('normal', png((128, 128, 255), mode='RGB')), strength=.5, orientation='opengl-positive-y')
        library.slot('base_color', 'rgb', base, strength=.5).slot('opacity', 'a', base, strength=.5)
        library.slot('metallic', 'b', strength=.5).slot('roughness', 'g', strength=.5).slot('occlusion', 'r', strength=.25)
        library.slot('emission', 'rgb', base, strength=1.5).slot('transmission', 'r', strength=.5).slot('thickness', 'g')
        library.slot('clearcoat', 'r', strength=.5).slot('clearcoat_roughness', 'g', strength=.5)
        library.slot('sheen_color', 'rgb', base, strength=.5).slot('sheen_roughness', 'a', strength=.5)
        library.slot('anisotropy', 'b', straight, strength=.5).slot('iridescence', 'r', strength=.5)
        geometry, report = library.apply()
        material = geometry.materials[0]
        images = {}

        def walk(value):
            for key, child in value.items() if isinstance(value, dict) else ():
                if key.endswith('Texture'):
                    images[key] = geometry.images[geometry.textures[child.pop('index')]['source']].data
                walk(child)
        document = self.written(geometry)
        walk(material)
        self.assertEqual(images, dict(
            baseColorTexture=base, emissiveTexture=base, sheenColorTexture=base, anisotropyTexture=straight,
            clearcoatNormalTexture=png((128, 128, 255), mode='RGB'), **dict.fromkeys(
                ('metallicRoughnessTexture', 'occlusionTexture', 'transmissionTexture', 'thicknessTexture', 'clearcoatTexture',
                 'clearcoatRoughnessTexture', 'sheenRoughnessTexture', 'iridescenceTexture'), PACKED)))
        self.assertEqual(material['pbrMetallicRoughness'], dict(
            baseColorFactor=[.5, .25, .25, .2], metallicFactor=.5, roughnessFactor=.4, baseColorTexture={},
            metallicRoughnessTexture={}))
        self.assertEqual((material['alphaMode'], material['alphaCutoff']), ('MASK', .3))
        self.assertEqual((material['occlusionTexture'], material['emissiveFactor']), ({'strength': .25}, [1, 1, 1]))
        extensions = material['extensions']
        self.assertEqual(extensions['KHR_materials_emissive_strength'], {'emissiveStrength': 3})
        self.assertEqual(extensions['KHR_materials_clearcoat'], dict(
            clearcoatFactor=.5, clearcoatRoughnessFactor=.25, clearcoatTexture={}, clearcoatRoughnessTexture={},
            clearcoatNormalTexture={'scale': .5}))
        self.assertEqual(extensions['KHR_materials_sheen'], dict(
            sheenColorFactor=[.5, .5, .5], sheenRoughnessFactor=.5, sheenColorTexture={}, sheenRoughnessTexture={}))
        self.assertEqual([extensions['KHR_materials_' + name][field] for name, field in (
            ('transmission', 'transmissionFactor'), ('volume', 'thicknessFactor'), ('anisotropy', 'anisotropyStrength'),
            ('iridescence', 'iridescenceFactor'))], [.25, 2, .5, .5])
        self.assertEqual(report['materials'][0]['unused_slots'], [])
        # Slots that share an image and a sampler share one glTF texture.
        self.assertEqual([len(document[name]) for name in ('images', 'textures', 'samplers')], [4, 4, 1])

    def test_a_slot_without_a_surface_value_stands_alone(self):
        library = Library(double_sided=False)
        for slot, channels, data in (
                ('transmission', 'r', PACKED), ('clearcoat', 'r', PACKED), ('sheen_color', 'rgb', PACKED),
                ('anisotropy', 'b', png((255, 128, 9))), ('emission', 'rgb', PACKED)):
            library.slot(slot, channels, data, strength=.5)
        extensions = (material := library.exported())['extensions']
        self.assertEqual(extensions['KHR_materials_transmission']['transmissionFactor'], .5)
        self.assertEqual((extensions['KHR_materials_clearcoat']['clearcoatFactor'],
                          extensions['KHR_materials_clearcoat']['clearcoatRoughnessFactor']), (.5, 0))
        self.assertEqual((extensions['KHR_materials_sheen']['sheenColorFactor'],
                          extensions['KHR_materials_sheen']['sheenRoughnessFactor']), ([.5] * 3, 1))
        self.assertEqual(extensions['KHR_materials_anisotropy']['anisotropyStrength'], .5)
        self.assertEqual((material['emissiveFactor'], extensions['KHR_materials_emissive_strength']),
                         ([1, 1, 1], {'emissiveStrength': .5}))

    def test_maps_without_effect_are_left_out_and_reported(self):
        library = Library(metallic=0, clearcoat=dict(weight=0, roughness=0),
                          emission=dict(color=[0, 0, 0], strength_watts_per_square_meter=1))
        library.slot('emission', 'rgb').slot('clearcoat', 'r').slot('metallic', 'b').slot('height', 'r', strength=0).slot('normal', 'rgb', strength=0)
        geometry, report = library.apply()
        self.assertEqual(report['materials'][0]['unused_slots'], ['clearcoat', 'emission', 'height', 'metallic', 'normal'])
        self.assertEqual((geometry.images, geometry.textures), ([], []))
        self.written(geometry)
        # Roughness of a coat that the surface does not have.
        self.assertEqual(Library().slot('clearcoat_roughness', 'g').apply()[1]['materials'][0]['unused_slots'],
                         ['clearcoat_roughness'])

    def test_placement_sampling_and_uv_set(self):
        library = Library().slot('normal', 'rgb', strength=2, texcoord=1, scale=(2, 3, 1), offset=(.25, .5, 0), rotation=.75,
                                 wrap='mirror', filter='mipmap')
        library.slot('occlusion', 'r', wrap='clamp', filter='nearest').slot('emission', 'rgb', offset=(0, .5, 0))
        geometry, report = library.apply()
        material = geometry.materials[0]
        self.assertEqual(material['normalTexture'], dict(index=0, texCoord=1, scale=2, extensions={
            'KHR_texture_transform': dict(scale=[2, 3], offset=[.25, .5], rotation=.75)}))
        self.assertEqual(material['occlusionTexture'], dict(index=1))
        self.assertEqual(material['emissiveTexture']['extensions'], {'KHR_texture_transform': dict(offset=[0, .5])})
        self.assertEqual(geometry.samplers, [
            dict(magFilter=9729, minFilter=9987, wrapS=33648, wrapT=33648),
            dict(magFilter=9728, minFilter=9728, wrapS=33071, wrapT=33071),
            dict(magFilter=9729, minFilter=9729, wrapS=10497, wrapT=10497)])
        self.assertEqual(self.written(geometry)['extensionsUsed'], ['KHR_texture_transform'])

    def test_embedded_maps(self):
        library = Library()
        surface = library.material['surface']
        surface['normal'] = dict(texture=library.texture('normal'), strength=.5, orientation='opengl-positive-y')
        surface['occlusion'] = dict(texture=library.texture('occlusion'), strength=.5)
        geometry = library.apply()[0]
        self.assertEqual([geometry.materials[0][name] for name in ('normalTexture', 'occlusionTexture')],
                         [dict(index=0, scale=.5), dict(index=0, strength=.5)])
        self.written(geometry)

    def test_roughness_and_metallic_share_one_image(self):
        gray = png(80, 200, mode='L')
        for label, metallic, slots, channel in (
                ('metal factor zero', 0, [('roughness', 'g', PACKED)], None),
                ('blue is one', 1, [('roughness', 'g', png((0, 90, 255), mode='RGB'))], None),
                ('gray image, any channel', 1, [('roughness', 'r', gray), ('metallic', 'r', gray)], None),
                ('blue varies', 1, [('roughness', 'g', PACKED)], 'pack them'),
                ('gray image would scale metallic', 1, [('roughness', 'r', gray)], 'pack them'),
                ('metallic alone', 1, [('metallic', 'b', png((255, 90, 9)))], 'pack them'),
                ('two images', 1, [('roughness', 'g', PACKED), ('metallic', 'b', png((1, 2, 3)))], 'pack them'),
                ('wrong channel', 0, [('roughness', 'r', PACKED)], 'channel G')):
            library = Library(metallic=metallic)
            for slot in slots:
                library.slot(*slot)
            with self.subTest(label):
                if channel:
                    self.refuses(library.apply, text=channel)
                else:
                    self.assertIn('metallicRoughnessTexture', library.exported()['pbrMetallicRoughness'])
        moved = Library(metallic=1).slot('roughness', 'g').slot('metallic', 'b', scale=(2, 2, 1))
        self.refuses(moved.apply, text='pack them')

    def test_opacity_uses_the_base_color_alpha(self):
        clear, white = png((9, 9, 9, 99)), png((255, 255, 255, 99))

        def material(mode, *slots):
            library = Library(alpha_mode=mode)
            for slot in slots:
                library.slot(*slot)
            return library
        for label, library in dict(
                rgba=material('BLEND', ('base_color', 'rgba', clear)),
                shared=material('BLEND', ('base_color', 'rgb', clear), ('opacity', 'a', clear)),
                white=material('MASK', ('opacity', 'a', white)),
                solid=material('BLEND', ('base_color', 'rgb', png((9, 9, 9, 255)))),
                opaque=material('OPAQUE', ('base_color', 'rgb', clear))).items():
            with self.subTest(label):
                self.assertIn('baseColorTexture', library.exported()['pbrMetallicRoughness'])
        for label, library, text in (
                ('hidden alpha', material('BLEND', ('base_color', 'rgb', clear)), 'select channels'),
                ('two images', material('BLEND', ('base_color', 'rgb', PACKED), ('opacity', 'a', clear)), 'combine'),
                ('twice', material('BLEND', ('base_color', 'rgba', clear), ('opacity', 'a', clear)), 'combine'),
                ('colored alone', material('BLEND', ('opacity', 'a', clear)), 'combine'),
                ('red', material('BLEND', ('opacity', 'r', clear)), 'channel A')):
            with self.subTest(label):
                self.refuses(library.apply, text=text)

    def test_unsupported_surfaces_are_refused(self):
        film = dict(weight=1, ior=1.3, thickness_min_nanometers=100, thickness_max_nanometers=400)
        volume = dict(thickness_meters=.1, attenuation_distance_meters=1, attenuation_color=[1, 1, 1])
        for label, library, text in (
                ('film range', Library(iridescence=film), 'film thickness'),
                ('hidden volume', Library(volume=volume), 'transmission'),
                ('two-sided volume', Library(volume=volume, transmission=1, double_sided=True), 'double-sided'),
                ('thickness alone', Library(transmission=1).slot('thickness', 'g'), 'volume'),
                ('film alone', Library().slot('iridescence', 'r'), 'iridescence'),
                ('coat channel', Library().slot('clearcoat', 'g'), 'channel R'),
                ('turned', Library().slot('anisotropy', 'b', png((255, 90, 9))), 'direction'),
                ('shortened', Library().slot('anisotropy', 'b', png((9, 128, 9))), 'direction'),
                ('third dimension', Library().slot('occlusion', 'r', scale=(1, 1, 2)), 'two-dimensional'),
                ('third offset', Library().slot('occlusion', 'r', offset=(0, 0, 1)), 'two-dimensional'),
                ('linear color', Library().slot('emission', 'rgb', encoding='linear-srgb'), 'sRGB')):
            with self.subTest(label):
                self.refuses(library.apply, text=text)
        scatter = dict(weight=1, radius_meters=[1, 1, 1], color=[1, 1, 1], method='burley')
        for label, library in (('subsurface', Library(subsurface=scatter)), ('height', Library().slot('height', 'r'))):
            with self.subTest(label):
                self.refuses(library.apply, 'LOOKDEV_UNSUPPORTED', label)
                library.material['render_policy'].update(strict=False, allow_approximations=True, fallback='bake')
                self.refuses(library.apply, text=label)
        self.refuses(Library(base_color=[1, 1, 1, 1]).slot('base_color', 'rgb', strength=1.5).apply, 'RIG_MATERIAL')
        self.refuses(Library(clearcoat=dict(weight=1, roughness=0)).slot('clearcoat', 'r', strength=2).apply, 'RIG_MATERIAL')

    def test_images_are_verified_and_must_be_png_or_jpeg(self):
        library = Library().slot('emission', 'rgb')
        registry, reference = library.registry()
        self.refuses(lambda: apply_materials(triangle(), registry, {0: reference}), text='missing')
        wrong = dict.fromkeys(library.payloads, b'other')
        self.refuses(lambda: apply_materials(triangle(), registry, {0: reference}, wrong), 'TEXTURE_HASH')
        self.refuses(lambda: apply_materials(triangle(), registry, {0: reference}, [PACKED]), text='Payloads')
        for kind, accepted in (('JPEG', True), ('WEBP', False)):
            stream = io.BytesIO()
            Image.new('RGB', (4, 4), (10, 90, 200)).save(stream, format=kind)
            library = Library().slot('emission', 'rgb', stream.getvalue())
            if accepted:
                geometry = library.apply()[0]
                self.assertEqual(geometry.images[0].mime_type, 'image/jpeg')
                self.written(geometry)
            else:
                self.refuses(library.apply, text='PNG or JPEG')

    def test_only_assigned_slots_change_and_inputs_stay(self):
        library = Library(clearcoat=dict(weight=1, roughness=0), sheen=dict(weight=1, color=[1, 1, 1], roughness=1))
        registry, reference = library.slot('clearcoat', 'r').slot('emission', 'rgb', png((1, 2, 3))).registry()
        kept = dict(name='Kept', extensions=dict(KHR_materials_sheen=dict(sheenColorFactor=[1, 1, 1])),
                    pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))
        geometry = triangle(material=kept)
        geometry.materials.append(dict(name='Replaced'))
        geometry.images, geometry.textures = [TextureImage('old', 'image/png', PACKED)], [dict(source=0)]
        geometry.extensions_used = ['KHR_materials_sheen']
        before = deepcopy(geometry)
        result, report = apply_materials(geometry, registry, {1: reference}, library.payloads)
        for name in ('materials', 'images', 'textures', 'samplers', 'extensions_used'):
            self.assertEqual(getattr(geometry, name), getattr(before, name))
        self.assertEqual((result.materials[0], result.materials[1]['name']), (kept, 'ceramic'))
        self.assertEqual(result.materials[1]['extras'], dict(
            hatchLookdevReference=reference, hatchEffectiveSha256=registry.effective_material(reference)['sha256']))
        # The coat image was there already: it gets another texture, because its sampler differs.
        self.assertEqual((len(result.images), sorted(item['source'] for item in result.textures)), (2, [0, 0, 1]))
        self.assertEqual(result.extensions_used, ['KHR_materials_sheen', 'KHR_materials_clearcoat'])
        self.assertEqual((report['extensions'], report['materials'][0]['slot']),
                         (['KHR_materials_clearcoat', 'KHR_materials_sheen'], 1))
        self.written(result)
        for assignments in ({}, {2: reference}, {-1: reference}, {True: reference}, [reference]):
            with self.subTest(assignments=str(assignments)[:9]):
                self.refuses(lambda: apply_materials(geometry, registry, assignments, library.payloads))

    def test_directions_need_tangents_or_texture_coordinates(self):
        library = Library(anisotropy=dict(strength=1, direction=[1, 0], rotation_radians=0))
        self.refuses(lambda: library.apply(triangle('NORMAL')), text='Anisotropy needs')
        for attributes in (('NORMAL', 'TANGENT'), ('NORMAL', 'TEXCOORD_0')):
            self.written(library.apply(triangle(*attributes))[0])
        # A material that stays is left to the strict export.
        kept = triangle('NORMAL', material=dict(extensions=dict(KHR_materials_anisotropy=dict(anisotropyStrength=1))))
        kept.materials.append({})
        registry, reference = Library().registry()
        result = apply_materials(kept, registry, {1: reference})[0]
        self.refuses(lambda: check_extensions(result), text='Anisotropy needs')
        second = Library().slot('anisotropy', 'b', png((255, 128, 9)), texcoord=1)
        self.refuses(lambda: second.apply(triangle('NORMAL', 'TEXCOORD_0', 'TEXCOORD_1')), text='Anisotropy needs')
        self.written(second.apply()[0])
        self.refuses(second.slot('normal', 'rgb').apply, text='one UV set')
        self.refuses(lambda: Library().slot('emission', 'rgb', texcoord=1).apply(triangle('NORMAL', 'TEXCOORD_0')), 'RIG_TEXTURE_UV')

    def test_strict_export_checks_ready_made_materials(self):
        def material(name, extra=None, **values):
            return dict(extra or {}, extensions={'KHR_materials_' + name: values})
        texture = dict(index=0)
        accepted = dict(
            transform=material('sheen', sheenRoughnessTexture=dict(texture, extensions=dict(KHR_texture_transform=dict(rotation=1)))),
            ior=material('ior', ior=0), unlit=material('unlit'), empty=material('volume') | dict(
                extensions=dict(KHR_materials_volume={}, KHR_materials_transmission={})))
        refused = dict(
            extension=(material('imaginary'), None), field=(material('ior', index=1.5), None),
            nested=(material('ior', extensions={}), None), shape=(dict(extensions=dict(KHR_materials_ior=[])), None),
            unlit=(dict(extensions=dict(KHR_materials_unlit={}, KHR_materials_ior={})), None),
            emissive=(material('emissive_strength', emissiveStrength=2), None),
            black=(material('emissive_strength', dict(emissiveFactor=[0, 0, 0]), emissiveStrength=2), None),
            volume=(material('volume', thicknessFactor=1), None),
            info=(dict(normalTexture=dict(texture, strength=1)), None),
            placement=(dict(emissiveTexture=dict(texture, extensions=dict(KHR_texture_transform=dict(angle=1)))), None),
            other=(dict(emissiveTexture=dict(texture, extensions=dict(EXT_other={}))), None),
            coat=(material('clearcoat', clearcoatFactor=1.1), 'RIG_MATERIAL'), low=(material('ior', ior=.5), 'RIG_MATERIAL'),
            sheen=(material('sheen', sheenColorFactor=[1, 1]), 'RIG_MATERIAL'),
            distance=(material('volume', attenuationDistance=0), 'RIG_MATERIAL'),
            boolean=(material('transmission', transmissionFactor=True), 'RIG_MATERIAL'),
            text=(material('anisotropy', anisotropyRotation='1'), 'RIG_MATERIAL'),
            film=(material('iridescence', iridescenceThicknessMinimum=-1), 'RIG_MATERIAL'))

        def geometry(value):
            result = triangle(material=value)
            result.images, result.textures = [TextureImage('image', 'image/png', PACKED)], [dict(source=0)]
            return result
        for label, value in accepted.items():
            with self.subTest(label):
                # Declared from the materials, whatever the geometry says.
                names = {*value['extensions'], *(['KHR_texture_transform'] if label == 'transform' else [])}
                self.assertEqual(self.written(geometry(value))['extensionsUsed'], sorted(names))
        for label, (value, code) in refused.items():
            target = self.root / 'refused'
            with self.subTest(label):
                self.refuses(lambda: export_mesh(geometry(value), target, extensions=True), code or 'LOOKDEV_GLTF_PBR')
                self.assertFalse(target.exists())
        self.refuses(lambda: check_extensions(triangle(material=dict(normalTexture=dict(index=0)))), 'RIG_TEXTURE_REFERENCE')
        diffuse = triangle('NORMAL', 'TEXCOORD_0', material=dict(
            name='Paint', pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=.65)))
        export_mesh(diffuse, self.root / 'obj', format='obj')
        self.refuses(lambda: export_mesh(diffuse, self.root / 'extended', format='obj', extensions=True), 'MODEL3D_EXPORT_LOSS')

    def test_rigged_export_and_native_reimport(self):
        rig = fixture(self.root)
        plain, strict = self.root / 'plain.glb', self.root / 'strict.glb'
        export_gltf(rig, plain)
        export_gltf(rig, strict, extensions=True)
        self.assertEqual(plain.read_bytes(), strict.read_bytes())
        registry, reference = Library(clearcoat=dict(weight=.5, roughness=.1), ior=1.4).registry()
        rig = replace(rig, geometry=apply_materials(rig.geometry, registry, {0: reference})[0])
        rig.geometry.extensions_used = []
        export_gltf(rig, strict, extensions=True)
        model = load_character_model(strict)
        self.assertEqual(model.geometry.materials, rig.geometry.materials)
        self.assertEqual(model.geometry.extensions_used, ['KHR_materials_clearcoat', 'KHR_materials_ior'])
        self.assertIsNotNone(model.skeleton)
        if KHRONOS:
            self.assertEqual(validate_gltf(strict)['issues']['numErrors'], 0)

    def test_blender_adapter_writes_the_same_material(self):
        library = Library(double_sided=True, ior=1.4, transmission=.2, clearcoat=dict(weight=.7, roughness=.3),
                          specular=dict(strength=1, color=[1, 1, 1]))
        registry, reference = library.registry()
        self.assertEqual(gltf_material(material_plan(registry, reference)), library.exported())

    def test_inherited_material_uses_effective_values(self):
        library = Library(clearcoat=dict(weight=1, roughness=.5))
        registry, base = library.registry()
        instance = {key: value for key, value in library.material.items()
                    if key not in ('surface', 'texture_slots', 'variants', 'workflow')}
        instance.update(id='dry', kind='material-instance3d', base_material=base, dependencies=[base],
                        overrides=dict(clearcoat=dict(weight=0, roughness=0), roughness=.9))
        registry = Registry([('material.json', canonical_bytes(library.material)), ('dry.json', canonical_bytes(instance))])
        geometry, _ = apply_materials(triangle(), registry, {0: registry.reference('dry', '1.0.0')})
        self.assertNotIn('extensions', geometry.materials[0])
        self.assertEqual(geometry.materials[0]['pbrMetallicRoughness']['roughnessFactor'], .9)
        self.assertEqual(check_extensions(geometry), [])


if __name__ == '__main__':
    unittest.main()
