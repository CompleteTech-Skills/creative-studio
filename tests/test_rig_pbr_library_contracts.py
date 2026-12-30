"""PBR preset validation, hostile input, evidence rules and the sourced reference presets."""
import contextlib
from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import pbr_library_contracts as pbr
from generate_schemas import build as generated_schemas
from lookdev_contracts import default_surface, validate_resource
from pbr_library_arch import presets as arch_presets
from pbr_library_contracts import PresetRegistry, estimated_fields, luminance, validate_preset
from pbr_library_material3d import material3d_from_preset
from pbr_library_metals import metal_presets
from pbr_library_polymers import polymer_presets
from rig_errors import RigError, decode_json

EXAMPLES = sorted((ROOT / 'examples/pbr-library').glob('*.json'))
DELETE = object()


def evidence(basis='estimated', *references):
    return dict(basis=basis, references=list(references), note='Fixture value.')


def dielectric(**changes):
    value = dict(schema_version=1, kind='pbr-material-preset', id='matte_plastic', version='1.0.0',
                 name='Matte plastic', category='polymers', base_color_space='linear-srgb',
                 base_color_linear=[.5, .5, .5], metallic=0, roughness=.6, ior=1.5, specular_ior_level=.5,
                 subsurface=None, transmission=None, clearcoat=None, sheen=None, anisotropy=None,
                 density_kg_m3=1050, texture_recipe=None, agx_luminance_range=[.4, .6], references=[
                     dict(id='handbook', citation='A handbook', url='https://example.org/table?id=1')])
    value.update(changes)
    value.setdefault('evidence', {name: evidence() for name in pbr.PHYSICAL_FIELDS if value[name] is not None})
    if 'density_kg_m3' in value['evidence']:
        value['evidence']['density_kg_m3'] = evidence('published', 'handbook')
    return value


def gray(level, **changes):
    return dielectric(base_color_linear=[level] * 3, agx_luminance_range=[level, level], **changes)


def metal(level=.9, **changes):
    return gray(level, **{**dict(metallic=1, ior=None, category='metals'), **changes})


def clear(weight=1, distance=None, color=None):
    return dict(weight=weight, attenuation_distance_meters=distance, attenuation_color=color)


FULL = dict(subsurface=dict(weight=.2, radius_meters=[.001, .0005, .0002], color=[.5, .4, .3], method='random-walk'),
            transmission=clear(.4, .01, [.9, .5, .1]), clearcoat=dict(weight=1, roughness=.05),
            sheen=dict(weight=.3, color=[1, 1, 1], roughness=.4),
            anisotropy=dict(strength=.5, rotation_radians=math.pi),
            texture_recipe=dict(pattern='woven_fabric', seed=7, tile_size_meters=.05, parameters=dict(threads=24)))


def record(path, content=b'fixture'):
    return dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))


def edit(value, path, new):
    """Copy value and set (or delete) the item at a slash-separated path."""
    value = deepcopy(value)
    *parents, last = [int(key) if key.isdigit() else key for key in path.split('/')]
    target = value
    for key in parents:
        target = target[key]
    if new is DELETE:
        del target[last]
    else:
        target[last] = new
    return value


class PresetCase(unittest.TestCase):
    def rejects(self, value, code, call=validate_preset):
        with self.assertRaises(RigError) as caught:
            call(value)
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)
        return caught.exception.report


class ContractTests(PresetCase):
    def test_valid_presets(self):
        for value in (dielectric(), dielectric(**FULL), metal(), gray(1., transmission=clear())):
            with self.subTest(name=value['category']):
                before = deepcopy(value)
                self.assertIs(validate_preset(value), value)
                self.assertEqual(value, before)

    def test_every_field_is_required_and_unknown_fields_are_rejected(self):
        value = dielectric(**FULL)
        self.rejects(dict(value, emission=1), 'PBR_SCHEMA')
        for name in value:
            with self.subTest(missing=name):
                self.rejects(edit(value, name, DELETE), 'PBR_KIND' if name == 'kind' else 'PBR_SCHEMA')
        for name in FULL:
            for key in value[name]:
                with self.subTest(lobe=name, missing=key):
                    self.rejects(edit(value, name + '/' + key, DELETE), 'PBR_SCHEMA')
            self.rejects(edit(value, name + '/extra', 1), 'PBR_SCHEMA')
        for version in (0, 2, True, '1'):
            self.rejects(dict(value, schema_version=version), 'PBR_SCHEMA')
        for other in (None, [], {}, 'x', dict(kind='material3d'), dict(kind=['pbr-material-preset'])):
            self.rejects(other, 'PBR_KIND')

    def test_albedo_bounds(self):
        # The two guesses named in the issue: a clipped white and a perfect mirror.
        self.rejects(gray(1.), 'PBR_LUMINANCE')
        self.rejects(gray(.5, roughness=0), 'PBR_SCHEMA')
        for level in (.015, .88):
            validate_preset(gray(level))
        for level in (0., .0149, .8801, 1.):
            report = self.rejects(gray(level), 'PBR_LUMINANCE')
            self.assertEqual(report['expected'], [.015, .88])
        # The bound is on luminance, so a saturated color may use a full channel.
        validate_preset(dielectric(base_color_linear=[1, 0, 0], agx_luminance_range=[.2, .22]))
        self.rejects(dielectric(base_color_linear=[0, 0, .2], agx_luminance_range=[.015, .02]), 'PBR_LUMINANCE')
        for color in ([1.01, .5, .5], [-.01, .5, .5], [.5, .5], [.5] * 4, [True] * 3, ['.5'] * 3, None):
            self.rejects(dielectric(base_color_linear=color), 'PBR_SCHEMA')
        self.rejects(dielectric(base_color_space='srgb'), 'PBR_SCHEMA')

    def test_only_bare_metal_and_clear_glass_may_exceed_the_albedo_bound(self):
        validate_preset(metal(.99))
        self.rejects(metal(.9901), 'PBR_LUMINANCE')
        self.rejects(metal(1.), 'PBR_LUMINANCE')
        self.rejects(metal(.0149), 'PBR_LUMINANCE')
        self.rejects(gray(.9, metallic=.999), 'PBR_LUMINANCE')
        self.rejects(gray(.9, transmission=clear(.999)), 'PBR_LUMINANCE')
        self.rejects(gray(.0149, transmission=clear()), 'PBR_LUMINANCE')

    def test_full_transmission_keeps_partial_metals_within_albedo_bounds(self):
        for metallic in (.001, .5, .999):
            with self.subTest(metallic=metallic):
                value = gray(.88, metallic=metallic, transmission=clear())
                self.assertEqual(pbr.base_color_role(validate_preset(value)), 'albedo')
                self.rejects(gray(1, metallic=metallic, transmission=clear()), 'PBR_LUMINANCE')
                self.rejects(dict(value, agx_luminance_range=[.88, 1]), 'PBR_LUMINANCE_RANGE')

    def test_subsurface_color_uses_albedo_bounds(self):
        for weight in (.2, 1):
            value = dielectric(subsurface=dict(FULL['subsurface'], weight=weight))
            for color in ([.015] * 3, [.88] * 3, [1, 0, 0]):
                validate_preset(edit(value, 'subsurface/color', color))
            for level in (0, .0149, .8801, 1):
                with self.subTest(weight=weight, level=level):
                    report = self.rejects(edit(value, 'subsurface/color', [level] * 3), 'PBR_LUMINANCE')
                    self.assertEqual(report['asset'], 'subsurface/color')
                    self.assertEqual(report['expected'], [.015, .88])

    def test_declared_luminance_range(self):
        for limits in ([.6, .4], [.51, .6], [.4, .49], [.01, .6], [.4, .89]):
            with self.subTest(limits=limits):
                self.rejects(dielectric(agx_luminance_range=limits), 'PBR_LUMINANCE_RANGE')
        self.rejects(edit(metal(), 'agx_luminance_range', [.8, .995]), 'PBR_LUMINANCE_RANGE')
        for limits in ([.5], [.4, .5, .6], [.4, 1.1], [-.1, .6], None):
            self.rejects(dielectric(agx_luminance_range=limits), 'PBR_SCHEMA')

    def test_index_of_refraction(self):
        for ior in (1.0001, 1.33, 3.5):
            validate_preset(dielectric(ior=ior))
        for ior in (.99, 3.51, 0, -1.5, '1.5', True, [1.5]):
            with self.subTest(ior=ior):
                self.rejects(dielectric(ior=ior), 'PBR_SCHEMA')
        for ior in (1, math.nextafter(1, 2), math.nextafter(1.0001, 1)):
            report = self.rejects(dielectric(ior=ior, metallic=.5), 'PBR_IOR')
            self.assertEqual(report['expected'], [1.0001, 3.5])
            self.rejects(dielectric(ior=ior), 'PBR_IOR')
        self.rejects(dielectric(ior=None), 'PBR_IOR')
        self.rejects(gray(.5, metallic=.5, ior=None), 'PBR_IOR')
        validate_preset(metal(ior=1.))

    def test_material_consistency(self):
        for name in ('transmission', 'subsurface'):
            self.rejects(metal(**{name: FULL[name]}), 'PBR_CONFLICT')
            validate_preset(gray(.5, metallic=.5, **{name: FULL[name]}))
        self.rejects(dielectric(transmission=clear(1, .01, None)), 'PBR_ATTENUATION')
        self.rejects(dielectric(transmission=clear(1, None, [1, 1, 1])), 'PBR_ATTENUATION')

    def test_float32_material_floors(self):
        value = dielectric(**FULL)
        for path in ('roughness', 'clearcoat/roughness', 'specular_ior_level', 'subsurface/weight',
                     'clearcoat/weight', 'transmission/weight', 'sheen/weight', 'anisotropy/strength'):
            with self.subTest(path=path):
                validate_preset(edit(value, path, .001))
                for number in (0, 1e-300, math.nextafter(.001, 0)):
                    self.rejects(edit(value, path, number), 'PBR_SCHEMA')

    def test_specular_level_fits_material_strength(self):
        for level in (0, math.nextafter(.5, 1), .51, .6):
            with self.subTest(level=level):
                self.rejects(dielectric(specular_ior_level=level), 'PBR_SCHEMA')

    def test_ranges(self):
        value = dielectric(**FULL)
        for path, bad in (('metallic', 1.1), ('metallic', -.1), ('roughness', 1.1), ('specular_ior_level', 1.1),
                          ('subsurface/weight', 0), ('subsurface/radius_meters/0', -1), ('subsurface/method', 'x'),
                          ('transmission/weight', 0), ('transmission/attenuation_distance_meters', 0),
                          ('clearcoat/weight', 0), ('clearcoat/roughness', 0), ('sheen/weight', 0),
                          ('sheen/roughness', 2), ('anisotropy/strength', 0), ('anisotropy/rotation_radians', 7),
                          ('density_kg_m3', 0), ('density_kg_m3', 23001), ('category', 'metal'),
                          ('texture_recipe/seed', -1), ('texture_recipe/seed', 2**32), ('texture_recipe/seed', 1.5),
                          ('texture_recipe/tile_size_meters', 0), ('texture_recipe/pattern', '../x'),
                          ('texture_recipe/parameters', {'a b': 1}), ('texture_recipe/parameters', {'a': '1'}),
                          ('texture_recipe/parameters', {'p' + str(index): 1 for index in range(65)})):
            with self.subTest(path=path, bad=bad):
                self.rejects(edit(value, path, bad), 'PBR_SCHEMA')


class HostileInputTests(PresetCase):
    def test_nonfinite_numbers(self):
        value = dielectric(**FULL)
        for path in ('base_color_linear/0', 'roughness', 'ior', 'density_kg_m3', 'agx_luminance_range/0',
                     'transmission/attenuation_distance_meters', 'texture_recipe/parameters/threads'):
            for number in (math.nan, math.inf, -math.inf):
                with self.subTest(path=path, number=number):
                    self.rejects(edit(value, path, number), 'RIG_NONFINITE')

    def test_identifiers_text_and_links(self):
        value = dielectric()
        for path in ('id', 'version', 'references/0/id'):
            for bad in ('', '../a', 'a/b', 'a b', '-a', 'a\n', 'a' * 129, 'é', 1, None):
                with self.subTest(path=path, bad=bad):
                    self.rejects(edit(value, path, bad), 'PBR_SCHEMA')
        for path in ('name', 'references/0/citation', 'evidence/ior/note'):
            for bad in ('', ' ', '  \u00a0 ', 'a\nb', '\x1b[2J', '\ud800', 'x' * 1025, 1):
                with self.subTest(path=path, bad=bad):
                    self.rejects(edit(value, path, bad), 'PBR_SCHEMA')
        for bad in ('http://example.org/', 'javascript:alert(1)', 'file:///etc/passwd', 'https://a@example.org/',
                    'https://example.org:80/', 'https://example.org/a b', 'https://example.org/\n', 'https://', ''):
            with self.subTest(url=bad):
                self.rejects(edit(value, 'references/0/url', bad), 'PBR_SCHEMA')
        no_url = edit(value, 'references/0/url', None)
        validate_preset(no_url)
        self.rejects(edit(no_url, 'references/0/citation', ' '), 'PBR_SCHEMA')

    def test_raw_json(self):
        text = json.dumps(dielectric())
        for raw, code in ((text.replace('"ior"', '"ior": 1.4, "ior"', 1), 'RIG_JSON_DUPLICATE'),
                          (text.replace('1050', 'NaN'), 'RIG_NONFINITE'), (text.replace('1050', '1e999'), 'RIG_NONFINITE'),
                          (text[:-1], 'RIG_JSON'), ('[' * 100000, 'RIG_JSON'), (text.replace('1050', '9' * 5000), 'RIG_JSON')):
            with self.subTest(code=code, size=len(raw)):
                self.rejects(raw.encode(), code, decode_json)
        self.rejects(json.loads(text.replace('1050', '1' + '0' * 400)), 'PBR_SCHEMA')
        deep = []
        for _ in range(100):
            deep = [deep]
        self.rejects(dielectric(name=deep), 'RIG_JSON_DEPTH')
        self.rejects({**dielectric(), 1: 2}, 'RIG_SCHEMA')

    def test_extensions_are_optional_checked_payloads(self):
        def extended(*files):
            return dielectric(extensions=[dict(namespace='studio.notes', payload=file) for file in files])
        validate_preset(extended(record('notes.json'), record('notes.json')))
        for path in ('../a.json', '/a.json', 'a/../b.json', 'a\\b.json', 'C:/a.json', 'nul.json', 'a.json ', ''):
            with self.subTest(path=path):
                self.rejects(extended(record(path)), 'PBR_SCHEMA')
        self.rejects(extended(record('A.json'), record('a.json')), 'PBR_PATH')
        self.rejects(extended(record('cafe\u0301.json')), 'PBR_PATH')
        self.rejects(extended(record('a.json'), record('a.json', b'other')), 'PBR_HASH_CONFLICT')
        half = pbr.MAX_EXTENSION_BYTES // 2
        validate_preset(extended(dict(record('a'), bytes=half), dict(record('b'), bytes=half)))
        self.rejects(extended(dict(record('a'), bytes=half), dict(record('b'), bytes=half + 1)), 'PBR_LIMIT')


class EvidenceTests(PresetCase):
    def test_every_value_is_accounted_for(self):
        value = dielectric(**FULL)
        for name in value['evidence']:
            if name != 'density_kg_m3':
                with self.subTest(missing=name):
                    self.rejects(edit(value, 'evidence/' + name, DELETE), 'PBR_EVIDENCE')
        self.rejects(edit(dielectric(), 'evidence/sheen', evidence()), 'PBR_EVIDENCE')
        self.rejects(edit(dielectric(), 'evidence/name', evidence()), 'PBR_SCHEMA')

    def test_sources_are_cited_or_the_value_is_an_estimate(self):
        for basis in ('published', 'derived'):
            self.rejects(edit(dielectric(), 'evidence/ior', evidence(basis)), 'PBR_EVIDENCE')
            self.rejects(edit(dielectric(), 'evidence/ior', evidence(basis, 'missing')), 'PBR_REFERENCE')
            self.rejects(edit(dielectric(), 'evidence/ior', evidence(basis, 'handbook', 'handbook')), 'PBR_REFERENCE')
            validate_preset(edit(dielectric(), 'evidence/ior', evidence(basis, 'handbook')))
        self.rejects(edit(dielectric(), 'evidence/ior', evidence('measured', 'handbook')), 'PBR_SCHEMA')
        unused = [*dielectric()['references'], dict(id='other', citation='Unused', url=None)]
        self.rejects(edit(dielectric(), 'references', unused), 'PBR_REFERENCE')
        self.rejects(edit(dielectric(), 'references', dielectric()['references'] * 2), 'PBR_DUPLICATE')

    def test_only_model_defaults_are_conventions(self):
        convention = evidence('convention')
        validate_preset(edit(dielectric(), 'evidence/metallic', convention))
        validate_preset(edit(dielectric(), 'evidence/specular_ior_level', convention))
        for value, name in ((dielectric(), 'ior'), (dielectric(), 'roughness'), (dielectric(metallic=.5), 'metallic'),
                            (dielectric(specular_ior_level=.4), 'specular_ior_level')):
            with self.subTest(name=name):
                self.rejects(edit(value, 'evidence/' + name, convention), 'PBR_EVIDENCE')

    def test_estimates_are_named(self):
        value = edit(dielectric(), 'evidence/ior', evidence('published', 'handbook'))
        self.assertEqual(estimated_fields(value), ['base_color_linear', 'metallic', 'roughness', 'specular_ior_level'])


class RegistryTests(PresetCase):
    def test_lookup_is_ordered_filtered_and_copied(self):
        source = [dielectric(id='b'), metal(id='c'), dielectric(id='a')]
        registry = PresetRegistry(source)
        self.assertEqual(registry.ids(), ['a', 'b', 'c'])
        self.assertEqual(registry.ids('metals'), ['c'])
        self.assertEqual(registry.ids('arch'), [])
        source[0]['base_color_linear'][0] = 9
        registry.get('b')['base_color_linear'][0] = 9
        self.assertEqual(registry.get('b'), dielectric(id='b'))
        self.rejects('metal', 'PBR_CATEGORY', registry.ids)
        for name in ('missing', None, ['a']):
            self.rejects(name, 'PBR_UNKNOWN', registry.get)

    def test_invalid_collections(self):
        self.rejects([dielectric(id='a'), metal(id='A')], 'PBR_DUPLICATE', PresetRegistry)
        self.rejects([gray(1.)], 'PBR_LUMINANCE', PresetRegistry)
        self.rejects([None] * (pbr.MAX_PRESETS + 1), 'PBR_LIMIT', PresetRegistry)
        self.rejects(dielectric(), 'PBR_LIMIT', PresetRegistry)


class SchemaTests(unittest.TestCase):
    def test_generated_schema_matches_and_accepts_the_examples(self):
        from jsonschema import Draft202012Validator
        path = ROOT / 'profiles/pbr-material-preset.schema.json'
        schema = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(generated_schemas()[path], schema)
        Draft202012Validator.check_schema(schema)
        for example in EXAMPLES:
            Draft202012Validator(schema).validate(json.loads(example.read_text(encoding='utf-8')))

    def test_callers_cannot_change_the_schema(self):
        pbr.schemas()['pbr-material-preset.schema.json']['properties'].clear()
        self.assertIn('ior', pbr.schemas()['pbr-material-preset.schema.json']['properties'])

    def test_import_loads_no_optional_dependency(self):
        code = ("import sys; sys.path.insert(0, 'scripts'); import pbr_library_contracts; "
                "print([m for m in ('numpy', 'jsonschema', 'PIL', 'bpy') if m in sys.modules])")
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.stdout.strip(), '[]', result.stderr)


class ReferencePresetTests(unittest.TestCase):
    """Recompute the reference values from the numbers their sources publish."""

    @classmethod
    def setUpClass(cls):
        cls.registry = PresetRegistry([json.loads(path.read_text(encoding='utf-8')) for path in EXAMPLES])

    def test_estimates_are_marked(self):
        self.assertEqual({name: estimated_fields(self.registry.get(name)) for name in self.registry.ids()}, {
            'reference_fused_silica': ['base_color_linear', 'roughness', 'transmission'],
            'reference_neutral_gray_5': ['ior', 'roughness'], 'reference_silver_polished': ['roughness']})

    def test_silver_matches_johnson_and_christy(self):
        # n and k at 616.8, 548.6 and 450.9 nm, close to the peaks of red, green and blue.
        color = self.registry.get('reference_silver_polished')['base_color_linear']
        for channel, (n, k) in zip(color, ((.06, 4.152), (.06, 3.586), (.04, 2.657))):
            self.assertAlmostEqual(channel, ((n - 1)**2 + k**2) / ((n + 1)**2 + k**2), delta=.005)
        self.assertGreater(luminance(color), pbr.LUMINANCE_BOUNDS['albedo'][1])

    def test_fused_silica_matches_malitson(self):
        square = .5875618**2
        terms = ((.6961663, .0684043), (.4079426, .1162414), (.8974794, 9.896161))
        index = math.sqrt(1 + sum(b * square / (square - c**2) for b, c in terms))
        self.assertAlmostEqual(self.registry.get('reference_fused_silica')['ior'], index, places=5)

    def test_gray_matches_the_published_lab_value(self):
        middle = (50.76 + 16) / 116
        # D50 white; every component is above the linear segment of the L*a*b* curve.
        xyz = [white * part**3 for white, part in
               zip((.96422, 1, .82521), (middle - .13 / 500, middle, middle - .14 / 200))]
        bradford = ((.9555766, -.0230393, .0631636), (-.0282895, 1.0099416, .0210077), (.0122982, -.0204830, 1.3299098))
        srgb = ((3.2404542, -1.5371385, -.4985314), (-.9692660, 1.8760108, .0415560), (.0556434, -.2040259, 1.0572252))
        for matrix in (bradford, srgb):
            xyz = [sum(a * b for a, b in zip(row, xyz)) for row in matrix]
        for channel, expected in zip(self.registry.get('reference_neutral_gray_5')['base_color_linear'], xyz):
            self.assertAlmostEqual(channel, expected, places=4)

    def test_values_fit_the_existing_material_contract(self):
        material = json.loads((ROOT / 'examples/lookdev-contracts/ceramic.json').read_text(encoding='utf-8'))
        for preset in (*map(self.registry.get, self.registry.ids()), dielectric(**FULL), dielectric(specular_ior_level=.001)):
            with self.subTest(preset=preset['id']):
                surface = default_surface()
                surface.update(base_color=[*preset['base_color_linear'], 1], metallic=preset['metallic'],
                               roughness=preset['roughness'], base_color_space=preset['base_color_space'])
                surface['specular']['strength'] = preset['specular_ior_level'] * 2
                surface.update({name: preset[name] for name in ('ior', 'subsurface', 'clearcoat', 'sheen')
                                if preset[name] is not None})
                if preset['anisotropy']:
                    surface['anisotropy'].update(preset['anisotropy'])
                if preset['transmission']:
                    surface['transmission'] = preset['transmission']['weight']
                    if preset['transmission']['attenuation_color']:
                        surface['volume'] = dict(thickness_meters=.01, **{
                            name: preset['transmission'][name]
                            for name in ('attenuation_distance_meters', 'attenuation_color')})
                validate_resource(dict(material, surface=surface))


class Material3DTests(PresetCase):
    def setUp(self):
        fixture = json.loads((ROOT / 'examples/lookdev-contracts/ceramic.json').read_text(encoding='utf-8'))
        self.context = {key: fixture[key] for key in ('provenance', 'render_policy')}

    def convert(self, preset):
        return material3d_from_preset(preset, **self.context)

    def test_library_surfaces(self):
        defaults = default_surface()
        surfaces = {}
        for preset in metal_presets() + polymer_presets() + arch_presets():
            with self.subTest(preset=preset['id']):
                before = deepcopy(preset)
                material = self.convert(preset)
                validate_resource(material)
                self.assertEqual(preset, before)
                self.assertEqual(material['kind'], 'material3d')
                for key in ('id', 'version'):
                    self.assertEqual(material[key], preset[key])
                for key, value in self.context.items():
                    self.assertEqual(material[key], value)
                self.assertEqual(material['validation_status'], 'unvalidated')
                self.assertEqual(material['capabilities'], [])
                self.assertEqual(material['dependencies'], [])
                self.assertEqual(material['texture_slots'], {})
                self.assertNotIn('graph', material)
                surface = surfaces[preset['id']] = material['surface']
                self.assertEqual(surface['base_color'], [*preset['base_color_linear'], 1])
                for key in ('base_color_space', 'metallic', 'roughness'):
                    self.assertEqual(surface[key], preset[key])
                self.assertEqual(surface['ior'], defaults['ior'] if preset['ior'] is None else preset['ior'])
                self.assertEqual(surface['specular']['strength'], 2 * preset['specular_ior_level'])
                for key in ('clearcoat', 'subsurface', 'sheen'):
                    self.assertEqual(surface.get(key), preset[key] or defaults.get(key))
                self.assertEqual(surface['anisotropy'], {**defaults['anisotropy'], **(preset['anisotropy'] or {})})
        self.assertEqual(len(surfaces), 18)
        self.assertGreater(surfaces['brushed_aluminum_6061']['anisotropy']['strength'], 0)
        self.assertEqual(surfaces['aged_copper_patina']['metallic'], 0)
        self.assertGreater(surfaces['glossy_acrylic']['clearcoat']['weight'], 0)
        self.assertGreater(surfaces['translucent_silicone']['subsurface']['weight'], 0)
        self.assertGreater(surfaces['glazed_ceramic_white']['clearcoat']['weight'], 0)

    def test_nondefault_values_and_nested_copies(self):
        preset = dielectric(version='2.3.4', specular_ior_level=.2, **dict(FULL, transmission=None))
        before = deepcopy((preset, self.context))
        first = self.convert(preset)
        second = self.convert(preset)
        validate_resource(first)
        self.assertEqual(first['version'], preset['version'])
        surface = first['surface']
        self.assertEqual(surface['specular']['strength'], 2 * preset['specular_ior_level'])
        self.assertEqual(surface['sheen'], preset['sheen'])
        self.assertEqual(surface['anisotropy']['rotation_radians'], preset['anisotropy']['rotation_radians'])
        expected = deepcopy(first)
        surface['subsurface']['radius_meters'][0] = 0
        surface['sheen']['color'][0] = 0
        surface['clearcoat']['weight'] = 0
        surface['anisotropy']['direction'].reverse()
        first['provenance']['license'].clear()
        first['render_policy']['required_features'].clear()
        self.assertEqual((preset, self.context), before)
        self.assertEqual(second, expected)

    def test_unsupported_inputs_are_not_silently_dropped(self):
        extension = dict(namespace='studio.notes', payload=record('notes.json'))
        for field, value in (('category', 'soft_optics'), ('transmission', clear(.4)), ('extensions', [extension])):
            with self.subTest(field=field):
                preset = validate_preset(dielectric(**{field: value}))
                with self.assertRaises(RigError) as caught:
                    self.convert(preset)
                self.assertTrue(caught.exception.report['code'].startswith('PBR_'), caught.exception.report)

    def test_preset_and_caller_metadata_are_validated(self):
        self.rejects(edit(dielectric(), 'evidence/roughness', DELETE), 'PBR_EVIDENCE', self.convert)
        self.rejects(gray(1.), 'PBR_LUMINANCE', self.convert)
        valid = self.context
        self.context = edit(valid, 'provenance/created_at', '2026-02-30T00:00:00Z')
        self.rejects(dielectric(), 'LOOKDEV_TIMESTAMP', self.convert)
        self.context = edit(valid, 'render_policy/allow_approximations', True)
        self.rejects(dielectric(), 'LOOKDEV_POLICY', self.convert)


class CommandTests(unittest.TestCase):
    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = pbr.main(['validate', *map(str, arguments)])
        self.assertEqual((out if status else err).getvalue(), '')
        return status, json.loads((err if status else out).getvalue())

    def test_symlink_loops_are_relative_json_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            loop = root / 'loop'
            try:
                loop.symlink_to('loop', target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest('Directory symlinks unavailable')
            path = root / 'a.json'
            extensions = [dict(namespace='studio.notes', payload=record('loop/notes.json'))]
            path.write_text(json.dumps(dielectric(extensions=extensions)), encoding='utf-8')
            for asset, args in (('a.json', ('--file', loop / 'a.json')),
                                ('root', ('--file', path, '--root', loop)),
                                ('loop', ('--file', loop)),
                                ('loop/notes.json', ('--file', path))):
                with self.subTest(asset=asset):
                    status, result = self.run_cli(*args)
                    self.assertEqual((status, result['ok'], result['error']['asset']), (2, False, asset))
                    self.assertNotIn(str(root), str(result))

    def test_examples(self):
        self.assertEqual(len(EXAMPLES), 3)
        for path in EXAMPLES:
            status, result = self.run_cli('--file', path)
            self.assertEqual((status, result['ok'], result['sources_verified'], result['rendered']),
                             (0, True, False, False), result)

    def test_rounded_json_integers(self):
        almost_one = '0.99999999999999999'
        glass = gray(1, transmission=clear())
        extension = dict(namespace='studio.notes', payload=record('notes.json'))
        cases = (
            (metal(), 'metallic', almost_one),
            (glass, 'metallic', '1e-400'),
            (glass, 'transmission/weight', almost_one),
            (dielectric(), 'schema_version', almost_one),
            (dielectric(**FULL), 'texture_recipe/seed', '7.0000000000000001'),
            (dielectric(extensions=[extension]), 'extensions/0/payload/bytes', '7.0000000000000001'),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'preset.json'
            (path.parent / 'notes.json').write_bytes(b'fixture')
            for preset, field, literal in cases:
                with self.subTest(field=field, literal=literal):
                    # Insert the literal after serialization to preserve its exact digits.
                    raw = json.dumps(edit(preset, field, 'TOKEN')).replace('"TOKEN"', literal)
                    path.write_text(raw, encoding='utf-8')
                    status, result = self.run_cli('--file', path)
                    self.assertEqual(status, 2, result)
                    self.assertEqual(result['error']['code'], 'PBR_SCHEMA')
                    self.assertEqual(result['error']['asset'], '/' + field)
            path.write_text(json.dumps(gray(1, metallic=0.0, transmission=clear(1.0))), encoding='utf-8')
            self.assertEqual(self.run_cli('--file', path)[0], 0)

    def test_payload_bytes_and_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'presets').mkdir()
            path, notes = root / 'presets/a.json', root / 'notes.json'
            extensions = [dict(namespace='studio.notes', payload=record('notes.json'))]
            path.write_text(json.dumps(dielectric(extensions=extensions)), encoding='utf-8')

            def fails(code, *arguments):
                status, result = self.run_cli(*arguments)
                self.assertEqual((status, result['ok'], result['error']['code']), (2, False, code), result)

            notes.write_bytes(b'fixture')
            status, result = self.run_cli('--file', path, '--root', root)
            self.assertEqual((status, result['files']), (0, 1), result)
            notes.write_bytes(b'changed')
            fails('PBR_HASH', '--file', path, '--root', root)
            notes.write_bytes(b'longer than declared')
            fails('PBR_SIZE', '--file', path, '--root', root)
            fails('PBR_PATH', '--file', notes, '--root', root / 'presets')
            fails('PBR_ROOT', '--file', path, '--root', root / 'missing')
            path.write_bytes(b' ' * (pbr.MAX_PRESET_BYTES + 1))
            fails('RIG_LIMIT_JSON', '--file', path)
            path.write_text(json.dumps(gray(1.)), encoding='utf-8')
            fails('PBR_LUMINANCE', '--file', path)


if __name__ == '__main__':
    unittest.main()
