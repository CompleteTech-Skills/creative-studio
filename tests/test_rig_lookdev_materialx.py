"""MaterialX translation: values, texture placement, diagnostics and refusal of unsafe documents."""
from copy import deepcopy
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from PIL import Image

import lookdev_materialx as mtlx
from lookdev_contracts import Registry, canonical_bytes, validate_resource
from lookdev_textures import transform_uv
from rig_errors import RigError

NOW = '2026-01-02T03:04:05Z'
SECRET = 'zq-secret-name'
COLOR_ROLES = ('base-color', 'emission', 'sheen-color')


def resource(kind, identifier):
    return dict(schema_version=1, kind=kind, id=identifier, version='1.2.0', dependencies=[],
                provenance=dict(origin='procedural-fixture', tool='materialx-tests', created_at='2026-10-23T00:00:00Z',
                                source_hashes=[], attribution='Self-authored <fixture> & "tests"',
                                license=dict(identifier='CC0-1.0', source='self-authored')),
                validation_status='unvalidated', capabilities=[])


class Project:
    """Project files held in memory, read the way the command reads a folder."""

    def __init__(self):
        self.files = {}

    def read(self, path, limit):
        if path not in self.files:
            raise RigError('MISSING', 'missing')
        return self.files[path]

    def texture(self, role, mode='RGBA', **changes):
        name = changes.pop('name', role)
        stream = io.BytesIO()
        Image.new(mode, (4, 2), 128 if mode == 'L' else (128, 128, 255, 200)[:len(mode)]).save(stream, 'PNG')
        image, path = stream.getvalue(), 'textures/' + name + '.png'
        record = dict(**resource('texture3d', name), file=dict(path=path, sha256=hashlib.sha256(image).hexdigest(),
                                                               bytes=len(image)),
                      role=role, encoding='srgb' if role in COLOR_ROLES else 'data', width=4, height=2, channels=len(mode),
                      bit_depth=8, wrap='repeat', filter='mipmap',
                      normal_orientation='opengl-positive-y' if role == 'normal' else 'not-applicable')
        record.update(changes)
        payload, location = canonical_bytes(validate_resource(record)), 'library/' + name + '.json'
        self.files.update({path: image, location: payload})
        return dict(id=name, version='1.2.0', kind='texture3d', path=location, sha256=hashlib.sha256(payload).hexdigest())


def slot(reference, channels='r', **changes):
    return {**dict(texture=reference, texcoord=0, channels=channels, scale=[1, 1, 1], offset=[0, 0, 0],
                   rotation_radians=0, strength=1), **changes}


def material(surface=None, slots=None, **changes):
    value = dict(**resource('material3d', 'coated-shell'), workflow='metallic-roughness', texture_slots=slots or {}, variants={},
                 surface={**dict(base_color=[.2, .4, .6, 1], base_color_space='linear-srgb', metallic=.25, roughness=.24,
                                 ior=1.45, opacity=1, alpha_mode='OPAQUE', alpha_cutoff=.5, double_sided=False,
                                 normal_orientation='opengl-positive-y'), **(surface or {})},
                 render_policy=dict(strict=True, allow_approximations=False, required_features=['metallic-roughness'],
                                    fallback='reject'))
    references = mtlx._references(dict(surface=value['surface'], slots=value['texture_slots']))
    value['dependencies'] = list({canonical_bytes(item): item for item in references}.values())
    return validate_resource({**value, **changes})


def full_surface():
    return dict(specular=dict(strength=.7, color=[.9, .8, 1]), transmission=.3,
                volume=dict(thickness_meters=.01, attenuation_distance_meters=.123456789, attenuation_color=[.9, .5, .1]),
                subsurface=dict(weight=.2, radius_meters=[.01, .002, .0003], color=[.5, .4, .3], method='burley'),
                emission=dict(color=[.1, .2, 1], strength_watts_per_square_meter=12.5),
                clearcoat=dict(weight=.8, roughness=.05), sheen=dict(weight=.4, color=[.3, .2, .1], roughness=.6),
                anisotropy=dict(strength=.5, direction=[.6, .8], rotation_radians=.3),
                iridescence=dict(weight=.5, ior=1.33, thickness_min_nanometers=100, thickness_max_nanometers=400))


def textured(project):
    """The issue's fixture: base color, roughness, metallic, clearcoat, transmission and texture paths."""
    normal = project.texture('normal', 'RGB')
    surface = dict(transmission=.35, double_sided=True, alpha_mode='MASK', alpha_cutoff=.3, opacity=.9,
                   clearcoat=dict(weight=.8, roughness=.05, normal=dict(texture=normal, strength=.5,
                                                                       orientation='opengl-positive-y')))
    slots = dict(base_color=slot(project.texture('base-color'), 'rgba', scale=[2, 3, 1], offset=[.1, .2, 0],
                                 rotation_radians=.4, strength=.5),
                 metallic=slot(project.texture('metallic'), 'b', texcoord=2), roughness=slot(project.texture('roughness'), 'g'),
                 opacity=slot(project.texture('opacity', 'L')), normal=slot(normal, 'rgb', strength=.7),
                 clearcoat_roughness=slot(project.texture('clearcoat-roughness'), 'a'),
                 occlusion=slot(project.texture('occlusion')))
    return material(surface, slots)


def without_metadata(payload):
    return re.sub(rb' hatch_material3d="[^"]*"', b'', payload)


def document(shader='', nodes='', *, model='standard_surface', version='1.39', attributes='', top=''):
    return ('<?xml version="1.0"?><materialx version="%s"%s>%s<nodegraph name="NG">%s</nodegraph><%s name="S" '
            'type="surfaceshader">%s</%s><surfacematerial name="Brass_Plate" type="material"><input name="surfaceshader" '
            'type="surfaceshader" nodename="S"/></surfacematerial></materialx>' %
            (version, attributes, top, nodes, model, shader, model)).encode()


def value(name, kind, text):
    return '<input name="%s" type="%s" value="%s"/>' % (name, kind, text)


def load(payload, project=None, **options):
    return mtlx.import_material(payload, project and project.read, created_at=NOW, **options)


def status(report):
    return {(item['field'], item['status']) for item in report['diagnostics']}


class MaterialXCase(unittest.TestCase):
    def refused(self, code, operation, *arguments, **options):
        with self.assertRaises(RigError) as caught:
            operation(*arguments, **options)
        self.assertEqual(caught.exception.report['code'], 'LOOKDEV_MTLX_' + code)
        self.assertNotIn(SECRET, json.dumps(caught.exception.report))
        self.assertNotIn(SECRET, str(caught.exception))
        return caught.exception.report

    def assertNear(self, first, second, where=''):
        """Same structure, and numbers within the 1e-6 that the issue asks for."""
        if isinstance(first, dict):
            self.assertEqual(set(first), set(second), where)
            for key in first:
                self.assertNear(first[key], second[key], where + '.' + key)
        elif isinstance(first, list):
            self.assertEqual(len(first), len(second), where)
            for index, pair in enumerate(zip(first, second)):
                self.assertNear(*pair, where + '.' + str(index))
        elif isinstance(first, float) or isinstance(second, float):
            self.assertAlmostEqual(first, second, delta=1e-6, msg=where)
        else:
            self.assertEqual(first, second, where)


class RoundtripTests(MaterialXCase):
    def test_values_and_texture_paths_survive_both_shaders(self):
        project = Project()
        for original in (material(), material(full_surface()), textured(project),
                         material(dict(alpha_mode='BLEND', base_color=[.1, .1, .1, .5], opacity=.5)),
                         material(dict(alpha_mode='BLEND'))):
            for model, version in (('standard_surface', '1.38'), ('standard_surface', '1.39'), ('open_pbr_surface', '1.39')):
                with self.subTest(model=model, version=version, surface=sorted(original['surface'])):
                    payload, report = mtlx.export_material(original, project.read, model=model, version=version)
                    self.assertEqual(report['sha256'], hashlib.sha256(payload).hexdigest())
                    self.assertEqual(payload, mtlx.export_material(original, project.read, model=model, version=version)[0])
                    result, created, _ = load(payload, project)
                    for key in ('id', 'version', 'surface', 'texture_slots', 'render_policy'):
                        self.assertEqual(result[key], original[key])
                    self.assertEqual(result['provenance']['license'], original['provenance']['license'])
                    self.assertEqual(result['provenance']['source_hashes'], [report['sha256']])
                    self.assertEqual(created, {})
                    self.assertEqual(mtlx.export_material(result, project.read, model=model, version=version)[0], payload)
                    payloads = {path: data for path, data in project.files.items() if path.endswith('.png')}
                    records = [item for item in project.files.items() if item[0].endswith('.json')]
                    Registry([('material.json', canonical_bytes(result)), *records], payloads=payloads)

    def test_numbers_come_from_the_shader_inputs(self):
        original = material({**full_surface(), 'anisotropy': dict(strength=.5, direction=[1, 0], rotation_radians=.3)})
        expected = deepcopy(original['surface'])
        # Only the values that the export reports as kept for this tool may differ.
        expected['volume']['thickness_meters'] = 0
        expected['subsurface']['method'] = 'random-walk'
        expected['iridescence']['thickness_min_nanometers'] = 400
        for model in mtlx.MODELS:
            payload, report = mtlx.export_material(original, model=model)
            carried = {field for field, state in status(report) if state == 'carried'}
            wanted = {'surface.volume.thickness_meters', 'surface.subsurface.method',
                      'surface.iridescence.thickness_min_nanometers'}
            surface = deepcopy(expected)
            if model == 'standard_surface':
                wanted.add('surface.iridescence.weight')
                surface['iridescence']['weight'] = 1
            self.assertEqual(carried, wanted)
            result = load(without_metadata(payload))[0]
            self.assertNear(result['surface'], surface)

    def test_shader_inputs_are_the_ones_the_libraries_define(self):
        text = mtlx.export_material(material(full_surface()))[0].decode()
        for name, kind, number in (
                ('base', 'float', '1.0'), ('base_color', 'color3', '0.2, 0.4, 0.6'), ('metalness', 'float', '0.25'),
                ('specular_roughness', 'float', '0.24'), ('specular_IOR', 'float', '1.45'), ('coat', 'float', '0.8'),
                ('coat_roughness', 'float', '0.05'), ('transmission', 'float', '0.3'),
                ('transmission_depth', 'float', '0.123456789'), ('thin_film_thickness', 'float', '400.0'),
                ('subsurface_radius', 'color3', '0.01, 0.002, 0.0003'), ('emission', 'float', '12.5')):
            self.assertIn('<input name="%s" type="%s" value="%s" />' % (name, kind, number), text)
        text = mtlx.export_material(material(full_surface()), model='open_pbr_surface')[0].decode()
        for name, kind, number in (
                ('base_metalness', 'float', '0.25'), ('coat_weight', 'float', '0.8'), ('fuzz_weight', 'float', '0.4'),
                ('thin_film_thickness', 'float', '0.4'), ('coat_ior', 'float', '1.5'), ('coat_darkening', 'float', '0.0'),
                ('subsurface_radius', 'float', '0.01')):
            self.assertIn('<input name="%s" type="%s" value="%s" />' % (name, kind, number), text)
        # 0.3 rad plus the direction (0.6, 0.8), in degrees.
        self.assertRegex(text, r'name="amount" type="float" value="70\.31\d+"')

    def test_values_edited_in_another_tool_win(self):
        original = material({**full_surface(), 'double_sided': True})
        payload = mtlx.export_material(original)[0]
        edited = payload.replace(b'name="transmission_depth" type="float" value="0.123456789"',
                                 b'name="transmission_depth" type="float" value="2.5"')
        self.assertNotEqual(edited, payload)
        result, _, report = load(edited)
        self.assertEqual(result['surface']['volume']['attenuation_distance_meters'], 2.5)
        self.assertIn(('surface.volume', 'dropped'), status(report))
        # The other kept values still apply.
        self.assertTrue(result['surface']['double_sided'])
        self.assertEqual(result['surface']['subsurface'], original['surface']['subsurface'])

    def test_six_digit_numbers_of_a_resaved_document_keep_the_precision(self):
        original = material({**full_surface(), 'roughness': .123456789})
        payload = mtlx.export_material(original)[0].replace(b'value="0.123456789"', b'value="0.123457"')
        result = load(payload)[0]
        self.assertEqual(result['surface']['volume']['attenuation_distance_meters'], .123456789)
        self.assertAlmostEqual(result['surface']['roughness'], .123456789, delta=1e-6)

    def test_saved_metadata_has_no_character_that_breaks_a_resaved_document(self):
        kept = re.search(rb'hatch_material3d="([^"]*)"', mtlx.export_material(material())[0])[1]
        self.assertNotRegex(kept, rb'&(?!quot;)|[<>]')

    def test_texture_placement_matches_the_contract(self):
        """Evaluate the written nodes as MaterialX does and compare with transform_uv."""
        project = Project()
        reference = project.texture('roughness')
        points = [[0., 0.], [1., 0.], [.25, .75], [-.5, 2.]]
        for scale, offset, angle in (([1, 1], [0, 0], 0), ([2, 3], [.1, -.2], .4), ([-1, 2], [0, .5], -2.2), ([4, 4], [0, 0], 1.6)):
            item = slot(reference, scale=[*scale, 1], offset=[*offset, 0], rotation_radians=angle)
            payload = mtlx.export_material(material(slots=dict(roughness=item)), project.read)[0]
            graph = mtlx.parse(payload).child('NG_coated_shell')

            def numbers(node, name):
                return [float(x) for x in graph.child(node).child(name).get('value').split(',')]
            expected = transform_uv(points, scale=scale, offset=offset, rotation=angle, wrap='none')
            for (u, v), (wanted_u, wanted_v) in zip(points, expected):
                x, y = u, 1 - v  # MaterialX V points up.
                if angle or scale != [1, 1] or offset != [0, 0]:
                    sx, sy = numbers('roughness_scale', 'in2')
                    x, y = x * sx, y * sy
                    turn = math.radians(numbers('roughness_rotate', 'amount')[0])
                    x, y = math.cos(turn) * x + math.sin(turn) * y, -math.sin(turn) * x + math.cos(turn) * y
                    ox, oy = numbers('roughness_offset', 'in2')
                    x, y = x + ox, y + oy
                else:
                    self.assertIsNone(graph.child('roughness_uv'))
                self.assertAlmostEqual(x, wanted_u, places=9)
                self.assertAlmostEqual(1 - y, wanted_v, places=9)
            result = load(without_metadata(payload), project)[0]['texture_slots']['roughness']
            again = transform_uv(points, scale=result['scale'][:2], offset=result['offset'][:2],
                                 rotation=result['rotation_radians'], wrap='none')
            self.assertLess(abs(again - expected).max(), 1e-9)


class DiagnosticTests(MaterialXCase):
    def test_unmapped_values_are_named_and_strict_refuses_them(self):
        project = Project()
        original = material(dict(double_sided=True, height=dict(texture=project.texture('height'), scale_meters=.1, midlevel=.5)),
                            dict(occlusion=slot(project.texture('occlusion'))))
        report = mtlx.export_material(original, project.read)[1]
        fields = {'surface.double_sided', 'surface.height', 'texture_slots.occlusion'}
        self.assertEqual(status(report), {(field, 'carried') for field in fields})
        self.assertEqual(self.refused('UNMAPPED', mtlx.export_material, original, project.read, strict=True)['observed'],
                         sorted(fields))
        mtlx.export_material(material(), strict=True)

    def test_graph_and_variants_are_reported(self):
        graph = dict(id='graph', version='1.0.0', kind='material-graph3d', path='graph.json', sha256='0' * 64)
        look = dict(id='wet', version='1.0.0', kind='material-variant3d', path='wet.json', sha256='0' * 64)
        original = material(graph=graph, variants=dict(wet=look), dependencies=[graph, look])
        report = mtlx.export_material(original)[1]
        self.assertEqual(status(report), {('graph', 'dropped'), ('variants', 'dropped')})

    def test_untranslatable_shader_inputs_are_reported(self):
        shader = ''.join((value('diffuse_roughness', 'float', '0.4'), value('coat', 'float', '1'),
                          value('coat_IOR', 'float', '1.8'), value('thin_walled', 'boolean', 'true'),
                          value('transmission_color', 'color3', '1, 0, 0'), value(SECRET, 'float', '1'),
                          '<input name="metalness" type="float" nodegraph="NG" output="noise"/>'))
        nodes = '<noise2d name="n" type="float"/><output name="noise" type="float" nodename="n"/>'
        result, _, report = load(document(shader, nodes))
        for name in ('diffuse_roughness', 'coat_IOR', 'thin_walled', 'transmission_color', 'metalness'):
            self.assertIn(('shader.' + name, 'dropped'), status(report))
        self.assertIn(('shader', 'dropped'), status(report))
        self.assertNotIn(SECRET, json.dumps(report))
        self.assertEqual(result['surface']['metallic'], 0)
        self.refused('UNMAPPED', load, document(shader, nodes), strict=True)
        # The OpenPBR coat differs from the contract's coat even when the document does not say so.
        report = load(document(value('coat_weight', 'float', '1'), model='open_pbr_surface'))[2]
        self.assertLessEqual({('shader.coat_ior', 'dropped'), ('shader.coat_darkening', 'dropped')}, status(report))


class ForeignDocumentTests(MaterialXCase):
    def test_defaults_follow_the_shader_definition(self):
        for payload, color, roughness in ((document(), .8, .2), (document(model='open_pbr_surface'), .8, .3)):
            result, _, report = load(payload)
            self.assertEqual(result['surface']['base_color'], [color] * 3 + [1])
            self.assertEqual(result['surface']['roughness'], roughness)
            self.assertEqual(result['id'], 'Brass-Plate')
            self.assertEqual(result['provenance']['license']['identifier'], 'NOASSERTION')
            self.assertIn(('surface.double_sided', 'assumed'), status(report))
        old = document(value('base_color', 'color3', '0.5, 0.5, 0.5')).replace(b'name="S" type', b'name="S" version="1.0.0" type')
        self.assertNear(load(old)[0]['surface']['base_color'], [.4, .4, .4, 1.])

    def test_colors_are_converted_or_reported(self):
        result = load(document(value('base_color', 'color3', '0.5, 0.5, 0.5'), attributes=' colorspace="srgb_texture"'))[0]
        self.assertAlmostEqual(result['surface']['base_color'][0], .21404114, places=7)
        report = load(document(value('base_color', 'color3', '0.5, 0.5, 0.5'), attributes=' colorspace="acescg"'))[2]
        self.assertIn(('shader.base_color', 'dropped'), status(report))
        result = load(document(value('emission', 'float', '2') + value('emission_color', 'color3', '4, 2, 0')))[0]
        self.assertEqual(result['surface']['emission'], dict(color=[1., .5, 0.], strength_watts_per_square_meter=8.))

    def test_common_texture_nodes_become_slots_with_new_records(self):
        project = Project()
        project.texture('base-color')
        project.texture('roughness', name='orm')
        nodes = '''<input name="tint" type="float" value="0.5"/>
          <texcoord name="uv" type="vector2"/>
          <place2d name="place" type="vector2"><input name="texcoord" type="vector2" nodename="uv"/>
            <input name="scale" type="vector2" value="0.5, 0.25"/></place2d>
          <image name="color" type="color3"><input name="file" type="filename" value="base-color.png" colorspace="srgb_texture"/>
            <input name="texcoord" type="vector2" nodename="place"/></image>
          <multiply name="tinted" type="color3"><input name="in1" type="color3" nodename="color"/>
            <input name="in2" type="float" interfacename="tint"/></multiply>
          <image name="orm" type="vector3"><input name="file" type="filename" value="orm.png"/>
            <input name="uaddressmode" type="string" value="clamp"/><input name="vaddressmode" type="string" value="clamp"/></image>
          <extract name="g" type="float"><input name="in" type="vector3" nodename="orm"/><input name="index" type="integer" value="1"/></extract>
          <swizzle name="b" type="float"><input name="in" type="vector3" nodename="orm"/><input name="channels" type="string" value="z"/></swizzle>
          <output name="c" type="color3" nodename="tinted"/><output name="r" type="float" nodename="g"/><output name="m" type="float" nodename="b"/>'''
        shader = ''.join('<input name="%s" type="float" nodegraph="NG" output="%s"/>' % item
                         for item in (('base_color', 'c'), ('specular_roughness', 'r'), ('metalness', 'm')))
        payload = document(shader, nodes, attributes=' fileprefix="textures/"', version='1.38')
        result, created, report = load(payload, project, records='out/brass')
        slots = result['texture_slots']
        self.assertEqual({name: item['channels'] for name, item in slots.items()}, dict(base_color='rgb', roughness='g', metallic='b'))
        self.assertNear(slots['base_color']['scale'], [2., 4., 1.])
        self.assertNear(slots['base_color']['offset'], [0., -3., 0.])
        self.assertEqual(result['surface']['base_color'], [.5, .5, .5, 1])
        self.assertEqual(sorted(created), ['out/brass.%s.texture3d.json' % name for name in ('base-color', 'metallic', 'roughness')])
        record = created['out/brass.roughness.texture3d.json']
        self.assertEqual((record['file']['path'], record['wrap'], record['encoding'], record['channels']),
                         ('textures/orm.png', 'clamp', 'data', 4))
        self.assertEqual(report['new_textures'], sorted(created))
        images = {path: data for path, data in project.files.items() if path.endswith('.png')}
        Registry([('out/brass.json', canonical_bytes(result)), *((path, canonical_bytes(item)) for path, item in created.items())],
                 payloads=images)

    def test_one_channel_of_an_srgb_image_is_not_read_as_data(self):
        nodes = ('<image name="i" type="color3"><input name="file" type="filename" value="x.png" colorspace="srgb_texture"/></image>'
                 '<extract name="e" type="float"><input name="in" type="color3" nodename="i"/></extract>'
                 '<output name="o" type="float" nodename="e"/>')
        result, _, report = load(document('<input name="metalness" type="float" nodegraph="NG" output="o"/>', nodes))
        self.assertEqual(result['texture_slots'], {})
        self.assertIn(('shader.metalness', 'dropped'), status(report))

    def test_choice_of_material_and_shader(self):
        two = document().replace(b'</materialx>', b'<surfacematerial name="Other" type="material"/></materialx>')
        self.assertEqual(self.refused('MATERIAL', load, two)['observed'], 2)
        self.assertEqual(load(two, material='Brass_Plate')[0]['id'], 'Brass-Plate')
        self.refused('MATERIAL', load, two, material=SECRET)
        self.refused('SHADER', load, document(model='gltf_pbr'))
        self.refused('SHADER', load, two, material='Other')


class HostileDocumentTests(MaterialXCase):
    def test_entities_doctypes_and_includes_are_refused(self):
        body = document().decode().removeprefix('<?xml version="1.0"?>')
        bomb = ''.join('<!ENTITY a%d "%s">' % (i + 1, '&a%d;' % i * 10) for i in range(9))
        for text in ('<!DOCTYPE materialx>' + body,
                     '<!DOCTYPE m [<!ENTITY x SYSTEM "file:///etc/passwd">]>' + body.replace('Brass_Plate', '&x;'),
                     '<!DOCTYPE m [<!ENTITY a0 "a">' + bomb + ']>' + body.replace('Brass_Plate', '&a9;'),
                     '<!DOCTYPE m SYSTEM "http://127.0.0.1/' + SECRET + '.dtd">' + body,
                     body.replace('<nodegraph', '<xi:include xmlns:xi="http://www.w3.org/2001/XInclude" href="%s"/><nodegraph' % SECRET),
                     body.replace('<nodegraph', '<include xmlns="http://www.w3.org/2001/XInclude" href="x"/><nodegraph')):
            with self.subTest(text=text[:60]):
                self.refused('UNSAFE', load, text.encode())
        self.refused('UNSAFE', load, ('<?xml version="1.0" encoding="utf-16"?><!DOCTYPE m>' + body).encode('utf-16'))
        for payload in (b'<materialx', b'<other version="1.39"/>', b'\x00', document().replace(b'Brass', b'\xff')):
            self.refused('XML', load, payload)
        self.refused('LIMIT', load, b'')
        for version in ('1.37', '2.0', SECRET):
            self.refused('VERSION', load, document(version=version))

    def test_unsafe_texture_references_are_refused_even_when_unused(self):
        node = '<image name="i" type="color3"><input name="file" type="filename" value="%s"/></image>'
        for path in ('../' + SECRET, 'a/../../' + SECRET, '/etc/passwd', 'C:/x.png', '\\\\host\\x.png', 'a\\..\\x.png',
                     'file:///etc/passwd', 'https://example.com/x.png', './x.png', 'a//x.png', 'nul.png', 'x%0a.png\n', '~/x:y'):
            with self.subTest(path=path):
                self.refused('PATH', load, document(nodes=node % path))
        self.refused('PATH', load, document(nodes=node % 'x.png', attributes=' fileprefix="../"'))
        self.refused('PATH', load, document(nodes=node % 'x.png', attributes=' fileprefix="/tmp/"'))
        self.refused('PATH', load, document(top='<foo name="f"><parameter name="file" type="filename" value="../x"/></foo>'))

    def test_limits_loops_and_duplicates(self):
        self.refused('LIMIT', load, b'<materialx version="1.39">' + b'<a>' * 40 + b'</a>' * 40 + b'</materialx>')
        self.refused('LIMIT', load, b'<materialx version="1.39">' + b'<a/>' * 20_001 + b'</materialx>')
        self.refused('LIMIT', load, b' ' * (mtlx.MAX_DOCUMENT_BYTES + 1))
        self.refused('LIMIT', load, b'<materialx version="1.39" ' + b' '.join(b'a%d=""' % i for i in range(70)) + b'/>')
        self.refused('DUPLICATE', load, document(value('base', 'float', '1') * 2))
        connected = '<input name="base" type="float" nodegraph="NG" output="o"/>'
        loop = ('<multiply name="a" type="float"><input name="in1" type="float" nodename="b"/></multiply>'
                '<multiply name="b" type="float"><input name="in1" type="float" nodename="a"/></multiply>'
                '<output name="o" type="float" nodename="a"/>')
        self.assertIn(('shader.base', 'dropped'), status(load(document(connected, loop))[2]))
        # Each node reads the one before it twice, which is 2**30 paths.
        chain = ''.join('<multiply name="n%d" type="float">%s</multiply>' % (i, ''.join(
            '<input name="%s" type="float" %s/>' % (name, 'nodename="n%d"' % (i - 1) if i else 'value="1"')
            for name in ('in1', 'in2'))) for i in range(31))
        self.refused('LIMIT', load, document(connected, chain + '<output name="o" type="float" nodename="n30"/>'))

    def test_bad_numbers_are_refused(self):
        for text in ('nan', 'inf', '1e999', '', '1,2', '1_0', '0x1', '\u0661', '1 2', '9' * 65):
            with self.subTest(text=text):
                self.refused('VALUE', load, document(value('metalness', 'float', text)))
        for name, text in (('metalness', '1.5'), ('specular_IOR', '0'), ('specular_roughness', '-1')):
            with self.assertRaises(RigError) as caught:
                load(document(value(name, 'float', text)))
            self.assertEqual(caught.exception.report['code'], 'LOOKDEV_SCHEMA')
            self.assertTrue(caught.exception.report['asset'].startswith('surface.'))

    def test_damaged_kept_values_are_refused_or_ignored(self):
        payload = mtlx.export_material(material(full_surface()))[0]

        def replaced(change):
            kept = json.loads(re.search(rb'hatch_material3d="([^"]*)"', payload)[1].replace(b'&quot;', b'"'))
            change(kept)
            text = json.dumps(kept).replace('&', '&amp;').replace('<', '&lt;').replace('"', '&quot;').encode()
            return re.sub(rb'hatch_material3d="[^"]*"', lambda _: b'hatch_material3d="' + text + b'"', payload)
        for change in (lambda kept: kept.pop('units'), lambda kept: kept.update(units={SECRET: {}}), lambda kept: kept.pop('id'),
                       lambda kept: kept['units'].update(volume=[]), lambda kept: kept.update(schema_version=2),
                       lambda kept: kept['units']['volume']['surface'].update({SECRET: 1}), lambda kept: kept.update(textures=1)):
            self.refused('METADATA', load, replaced(change))
        for change in (lambda kept: kept.update(attribution=None), lambda kept: kept.update(id='../' + SECRET),
                       lambda kept: kept['render_policy'].update({SECRET: 1})):
            with self.assertRaises(RigError) as caught:
                load(replaced(change))
            self.assertNotIn(SECRET, json.dumps(caught.exception.report))
        # Wrong kept values cannot override the shader, whatever their type is.
        for item in (None, [], 'x', {}, dict(thickness_meters='x'), dict(thickness_meters=1, attenuation_distance_meters=9,
                                                                         attenuation_color=[1, 1, 1])):
            result, _, report = load(replaced(lambda kept: kept['units'].update(
                volume=dict(surface=dict(volume=item), texture_slots={}))))
            self.assertEqual(result['surface']['volume']['attenuation_distance_meters'], .123456789)
            self.assertIn(('surface.volume', 'dropped'), status(report))
        for item in (1, {}, dict(path=1, sha256=2, id=3, version=4, kind=5)):
            load(replaced(lambda kept: kept.update(textures=[item])))


class TextureFileTests(MaterialXCase):
    def test_changed_or_unsuitable_textures_are_refused_on_export(self):
        project = Project()
        original = textured(project)
        for path in ('library/roughness.json', 'textures/roughness.png'):
            saved = project.files[path]
            project.files[path] = saved + b' '
            self.refused('HASH', mtlx.export_material, original, project.read)
            project.files[path] = saved
        self.refused('TEXTURE', mtlx.export_material, original)
        self.refused('ROLE', mtlx.export_material, material(slots=dict(metallic=slot(project.texture('roughness')))), project.read)
        self.refused('CHANNEL', mtlx.export_material,
                     material(slots=dict(roughness=slot(project.texture('roughness', 'L'), 'g'))), project.read)

    def test_moved_records_are_described_again(self):
        project = Project()
        payload = mtlx.export_material(textured(project), project.read)[0]
        for path in [path for path in project.files if path.startswith('library/')]:
            del project.files[path]
        result, created, report = load(payload, project)
        self.assertEqual(len(created), 6)  # Both normal maps read one image.
        self.assertEqual(result['texture_slots']['roughness']['channels'], 'g')
        self.assertIn(('surface.occlusion', 'dropped'), status(report))
        result = load(payload.replace(b'2.0, 3.0', b'2.0, 4.0'), project)[0]
        self.assertAlmostEqual(result['texture_slots']['base_color']['scale'][1], 4)

    def test_damaged_images_and_missing_packages_give_own_errors(self):
        project = Project()
        payload = without_metadata(mtlx.export_material(textured(project), project.read)[0])
        whole = dict(project.files)
        for path in [path for path in whole if path.endswith('.png') and 'occlusion' not in path]:
            for damaged in (whole[path][:40], b'', b'not an image ' + SECRET.encode(), whole[path] + b'x'):
                project.files = {**whole, path: damaged}
                self.refused('IMAGE', load, payload, project)
        project.files = whole
        for name in ('PIL', 'numpy'):
            with mock.patch.dict(sys.modules, {name: None}):
                self.refused('DEPENDENCY', load, payload, project)
                load(document())  # A document without images needs neither package.
        from lookdev_contracts import _validator
        _validator.cache_clear()
        with mock.patch.dict(sys.modules, jsonschema=None), self.assertRaises(RigError) as caught:
            mtlx.export_material(material())
        self.assertIn('requirements-rig.txt', caught.exception.report['message'])


class CommandTests(MaterialXCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix=SECRET)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        project = Project()
        self.original = textured(project)
        for path, data in {**project.files, 'shell.json': canonical_bytes(self.original)}.items():
            (self.root / path).parent.mkdir(exist_ok=True)
            (self.root / path).write_bytes(data)

    def run_command(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = mtlx.main([str(item) for item in arguments])
        text = output.getvalue() + errors.getvalue()
        self.assertNotIn(SECRET, text)
        return code, json.loads(text)

    def failed(self, code, *arguments):
        status_code, result = self.run_command(*arguments)
        self.assertEqual((status_code, result['ok'], result['error']['code']), (2, False, code))

    def test_export_and_import(self):
        shell, document_, back = self.root / 'shell.json', self.root / 'shell.mtlx', self.root / 'back.json'
        code, report = self.run_command('export', '--input', shell, '--output', document_)
        self.assertEqual((code, report['ok'], report['textures'], report['network_calls']), (0, True, 7, False))
        self.assertEqual(report['sha256'], hashlib.sha256(document_.read_bytes()).hexdigest())
        code, report = self.run_command('import', '--input', document_, '--output', back, '--created-at', NOW)
        self.assertEqual((code, report['new_textures']), (0, []))
        result = json.loads(back.read_bytes())
        for key in ('surface', 'texture_slots', 'dependencies'):
            self.assertCountEqual(result[key], self.original[key])
        self.failed('LOOKDEV_MTLX_EXISTS', 'export', '--input', shell, '--output', document_)
        self.assertEqual(self.run_command('export', '--input', shell, '--output', document_, '--overwrite')[0], 0)
        self.failed('LOOKDEV_MTLX_UNMAPPED', 'export', '--input', shell, '--output', self.root / 'x.mtlx', '--strict')
        self.failed('LOOKDEV_MTLX_VERSION', 'export', '--input', shell, '--output', self.root / 'x.mtlx',
                    '--shader', 'open_pbr_surface', '--materialx-version', '1.38')
        self.assertFalse((self.root / 'x.mtlx').exists())

    def test_import_writes_new_records_beside_the_material(self):
        document_ = self.root / 'textures/plain.mtlx'
        code, _ = self.run_command('export', '--input', self.root / 'shell.json', '--output', document_)
        self.assertEqual(code, 0)
        self.assertIn(b'value="roughness.png"', document_.read_bytes())
        document_.write_bytes(without_metadata(document_.read_bytes()))
        code, report = self.run_command('import', '--input', document_, '--output', self.root / 'out/new.json', '--root', self.root)
        self.assertEqual((code, len(report['new_textures'])), (0, 6))
        # A document outside the project cannot say where its images are.
        self.failed('LOOKDEV_MTLX_FILE', 'import', '--input', document_, '--output', self.root / 'x.json', '--root', self.root / 'out')
        result = (self.root / 'out/new.json').read_bytes()
        entries = [('out/new.json', result), *((path, (self.root / path).read_bytes()) for path in report['new_textures'])]
        images = {'textures/' + path.name: path.read_bytes() for path in (self.root / 'textures').glob('*.png')}
        Registry(entries, payloads=images)

    def test_failures_name_no_local_path(self):
        shell = self.root / 'shell.json'
        elsewhere = self.root / 'library/shell.mtlx'
        self.failed('LOOKDEV_MTLX_LAYOUT', 'export', '--input', shell, '--output', elsewhere)
        self.failed('LOOKDEV_MTLX_LAYOUT', 'export', '--input', shell, '--output', self.root.parent / 'x.mtlx')
        self.failed('LOOKDEV_MTLX_INPUT', 'export', '--input', self.root / 'none.json', '--output', elsewhere)
        self.failed('LOOKDEV_MTLX_INPUT', 'import', '--input', self.root, '--output', self.root / 'x.json')
        broken = self.root / 'broken.json'
        for payload, code in ((b'{', 'RIG_JSON'), (b'[]', 'LOOKDEV_SCHEMA'), (b'{"kind": "%s"}' % SECRET.encode(), 'LOOKDEV_KIND'),
                              (canonical_bytes({**self.original, SECRET: 1}), 'LOOKDEV_SCHEMA'),
                              (canonical_bytes({**self.original, 'variants': {SECRET: {SECRET: 1}}}), 'LOOKDEV_SCHEMA'),
                              ((b'{"%s": 1, "%s": 2}' % ((SECRET.encode(),) * 2)), 'RIG_JSON_DUPLICATE'),
                              (canonical_bytes(json.loads((self.root / 'library/roughness.json').read_bytes())), 'LOOKDEV_MTLX_KIND')):
            broken.write_bytes(payload)
            self.failed(code, 'export', '--input', broken, '--output', self.root / 'x.mtlx')
        (self.root / 'textures/roughness.png').unlink()
        self.failed('LOOKDEV_MTLX_FILE', 'export', '--input', shell, '--output', self.root / 'x.mtlx')
        self.failed('LOOKDEV_MTLX_IO', 'import', '--input', self.plain(), '--output', shell / 'x.json')

    def plain(self):
        path = self.root / 'plain.mtlx'
        path.write_bytes(document())
        return path


if __name__ == '__main__':
    unittest.main()
