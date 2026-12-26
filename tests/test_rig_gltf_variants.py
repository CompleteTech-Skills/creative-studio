"""Real KHR_materials_variants export, import and refusal of hostile files."""
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
import lookdev_gltf_variants
from lookdev_gltf_variants import EXTENSION, MAX_VARIANTS, MaterialVariants, import_variants, validate_variants
from model3d_interchange import export_mesh
from model3d_mesh_contracts import validate_export
from rig_errors import RigError
from rig_gltf import export_geometry, export_gltf, read_gltf
from rig_import import load_character_model
from rig_interop import validate_gltf
from rig_models import Geometry, Mesh, TextureImage
from rig_test_helpers import fixture

# CI sets the flag, so a missing validator fails there instead of skipping.
KHRONOS = os.environ.get('HATCH_RIG_INTEROP_TEST') == '1' or bool(
    shutil.which('node') and (ROOT / 'tools/rig/node_modules/gltf-validator').is_dir())
NAMES = ['painted_red', 'brushed_steel', 'carbon_matte']


def product():
    """Two meshes and four materials; one look is textured, one needs extra extensions."""
    stream = io.BytesIO()
    Image.new('RGBA', (2, 2), (40, 80, 120, 255)).save(stream, format='PNG')
    triangle = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    body = Mesh('body', triangle, np.array([[0, 1, 2]]), material=0, name='Body',
                attributes={'NORMAL': np.tile([0., 0., 1.], (3, 1)),
                            'TEXCOORD_0': np.array([[0., 0.], [1., 0.], [0., 1.]])})
    trim = Mesh('trim', triangle + 2, np.array([[0, 1, 2]]), material=1, name='Trim',
                attributes={'NORMAL': np.tile([0., 0., 1.], (3, 1))})
    materials = [
        dict(name='Red paint', pbrMetallicRoughness=dict(baseColorFactor=[.8, .1, .1, 1.], metallicFactor=0.)),
        dict(name='Steel', pbrMetallicRoughness=dict(baseColorFactor=[.6, .6, .6, 1.], roughnessFactor=.3)),
        dict(name='Carbon', pbrMetallicRoughness=dict(baseColorTexture=dict(
            index=0, extensions=dict(KHR_texture_transform=dict(scale=[4., 4.])))),
            extensions=dict(KHR_materials_clearcoat=dict(clearcoatFactor=1.))),
        dict(name='Rubber', pbrMetallicRoughness=dict(metallicFactor=0., roughnessFactor=.9))]
    return Geometry([body, trim], materials, [TextureImage('weave', 'image/png', stream.getvalue())], [dict(source=0)])


def looks():
    return MaterialVariants(list(NAMES), {'body': {0: 0, 1: 1, 2: 2}, 'trim': {2: 3}})


class GltfVariantTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, name='looks.glb', variants=None, geometry=None):
        path = self.root / name
        export_geometry(geometry or product(), path, variants=variants or looks())
        return path

    def edited(self, change):
        """Re-encode a valid file after changing its JSON, as a hostile author could."""
        document = json.loads(self.write('valid.gltf').read_text(encoding='utf-8'))
        change(document)
        path = self.root / 'edited.gltf'
        path.write_text(json.dumps(document), encoding='utf-8')
        return path

    def refuses(self, path, code='LOOKDEV_GLTF_VARIANTS'):
        with self.assertRaises(RigError) as caught:
            import_variants(path)
        self.assertEqual(caught.exception.report['code'], code)

    def test_document_layout_matches_the_extension(self):
        document = read_gltf(self.write()).json
        self.assertEqual(document['extensions'][EXTENSION], {'variants': [{'name': name} for name in NAMES]})
        body, trim = (mesh['primitives'][0] for mesh in document['meshes'])
        self.assertEqual(body['material'], 0)
        self.assertEqual(body['extensions'][EXTENSION]['mappings'], [
            {'material': 0, 'variants': [0]}, {'material': 1, 'variants': [1]}, {'material': 2, 'variants': [2]}])
        self.assertEqual(trim['extensions'][EXTENSION]['mappings'], [{'material': 3, 'variants': [2]}])
        self.assertEqual(document['extensionsUsed'], [
            'KHR_materials_clearcoat', EXTENSION, 'KHR_texture_transform'])
        # The extension is optional for a viewer: the default look must stay readable.
        self.assertNotIn('extensionsRequired', document)

    def test_geometry_is_stored_once_whatever_the_number_of_looks(self):
        plain = self.root / 'plain.glb'
        export_geometry(product(), plain)
        one, many = read_gltf(plain), read_gltf(self.write())
        self.assertEqual(one.buffers, many.buffers)
        self.assertEqual(one.json['accessors'], many.json['accessors'])

    def test_variants_sharing_a_material_share_one_mapping(self):
        variants = MaterialVariants(list(NAMES), {'body': {2: 1, 0: 1, 1: 0}})
        path = self.write(variants=variants)
        self.assertEqual(read_gltf(path).json['meshes'][0]['primitives'][0]['extensions'][EXTENSION]['mappings'],
                         [{'material': 1, 'variants': [0, 2]}, {'material': 0, 'variants': [1]}])
        self.assertEqual(import_variants(path)[1], variants)

    def test_roundtrip_keeps_names_mappings_materials_and_source(self):
        names = ['', 'Größe 42 / 红', 'same', 'same']
        variants = MaterialVariants(names, {'body': {0: 2, 2: 1, 3: 0}})
        geometry = product()
        before = deepcopy((geometry.materials, geometry.extensions_used, variants))
        for name in ('looks.glb', 'looks.gltf'):
            with self.subTest(name=name):
                model, found = import_variants(self.write(name, variants, geometry))
                self.assertEqual(found, variants)
                self.assertEqual(model.geometry.materials, geometry.materials)
                self.assertEqual([mesh.material for mesh in model.geometry.meshes], [0, 1])
                self.assertEqual(model.report['material_variants'],
                                 dict(variants=4, mapped_meshes=1, dropped_fields=[]))
                again = self.root / ('again-' + name)
                export_geometry(model.geometry, again, variants=found)
                self.assertEqual(import_variants(again)[1], variants)
        self.assertEqual((geometry.materials, geometry.extensions_used, variants), before)

    def test_plain_reexport_does_not_claim_the_looks(self):
        model, _ = import_variants(self.write())
        path = self.root / 'default.glb'
        export_geometry(model.geometry, path)
        self.assertNotIn(EXTENSION, json.dumps(read_gltf(path).json))

    def test_instances_of_one_mesh_each_keep_its_looks(self):
        def instance(document):
            document['nodes'].append(dict(mesh=0, translation=[5, 0, 0]))
            document['scenes'][0]['nodes'].append(len(document['nodes']) - 1)
        model, variants = import_variants(self.edited(instance))
        self.assertEqual(len(model.geometry.meshes), 3)
        copy = model.geometry.meshes[2].id
        self.assertEqual(variants.mappings[copy], variants.mappings['body'])
        self.assertIsNot(variants.mappings[copy], variants.mappings['body'])

    def test_unread_fields_are_reported(self):
        def annotate(document):
            document['extensions'][EXTENSION]['variants'][0]['extras'] = {'sku': 'A-1'}
            document['meshes'][0]['primitives'][0]['extensions'][EXTENSION]['mappings'][0].update(name='x', unusual=1)
        model, variants = import_variants(self.edited(annotate))
        self.assertEqual(variants, looks())
        self.assertEqual(model.report['material_variants']['dropped_fields'],
                         ['mappings[].name', 'mappings[].other', 'variants[].extras'])

    def test_other_importers_still_refuse_a_multi_look_file(self):
        with self.assertRaises(RigError) as caught:
            load_character_model(self.write())
        self.assertEqual(caught.exception.report['code'], 'RIG_GLTF_EXTENSION')

    def test_export_rejects_invalid_records(self):
        cases = {
            'no names': MaterialVariants([], {}),
            'too many names': MaterialVariants(['x'] * (MAX_VARIANTS + 1), {}),
            'name is not text': MaterialVariants([1], {}),
            'surrogate': MaterialVariants(['\ud800'], {}),
            'long name': MaterialVariants(['x' * 4097], {}),
            'names is a string': MaterialVariants('red', {}),
            'unknown mesh': MaterialVariants(['a'], {'ghost': {0: 0}}),
            'empty mapping': MaterialVariants(['a'], {'body': {}}),
            'not a record': {'names': ['a']},
            'no texture coordinates': MaterialVariants(['a'], {'trim': {0: 2}})}
        references = {
            'variant out of range': {1: 0}, 'negative variant': {-1: 0}, 'boolean variant': {True: 0},
            'material out of range': {0: 4}, 'negative material': {0: -1}, 'boolean material': {0: True}}
        path = self.root / 'refused.glb'
        for codes, records in (('LOOKDEV_GLTF_VARIANTS', cases), ('RIG_GLTF_REFERENCE', {
                label: MaterialVariants(['a'], {'body': mapping}) for label, mapping in references.items()})):
            for label, variants in records.items():
                with self.subTest(label), self.assertRaises(RigError) as caught:
                    export_geometry(product(), path, variants=variants)
                self.assertEqual(caught.exception.report['code'], codes, label)
                self.assertFalse(path.exists())

    def test_import_rejects_hostile_documents(self):
        def root(document): return document['extensions'][EXTENSION]
        def primitive(document): return document['meshes'][0]['primitives'][0]
        def mapping(document): return primitive(document)['extensions'][EXTENSION]
        variants = {
            'no root record': lambda d: d.pop('extensions'),
            'root extensions is a list': lambda d: d.update(extensions=[EXTENSION]),
            'root record is a list': lambda d: d['extensions'].update({EXTENSION: []}),
            'undeclared': lambda d: d['extensionsUsed'].remove(EXTENSION),
            'variants missing': lambda d: root(d).pop('variants'),
            'variants empty': lambda d: root(d).update(variants=[]),
            'variant is text': lambda d: root(d).update(variants=['a', 'b', 'c']),
            'variant without name': lambda d: root(d)['variants'][1].pop('name'),
            'name is a number': lambda d: root(d)['variants'][1].update(name=7),
            'too many variants': lambda d: root(d).update(variants=[{'name': 'x'}] * (MAX_VARIANTS + 1)),
            'primitive record is text': lambda d: primitive(d).update(extensions={EXTENSION: 'x'}),
            'mappings missing': lambda d: mapping(d).pop('mappings'),
            'mappings empty': lambda d: mapping(d).update(mappings=[]),
            'mapping is a number': lambda d: mapping(d).update(mappings=[1]),
            'mapping without variants': lambda d: mapping(d)['mappings'][0].pop('variants'),
            'mapping with no variants': lambda d: mapping(d)['mappings'][0].update(variants=[]),
            'variant mapped twice': lambda d: mapping(d)['mappings'][1].update(variants=[0]),
            'variant repeated': lambda d: mapping(d)['mappings'][0].update(variants=[0, 0]),
            'missing texture coordinates': lambda d: primitive(d)['attributes'].pop('TEXCOORD_0')}
        references = {
            'variant out of range': lambda d: mapping(d)['mappings'][0].update(variants=[3]),
            'variant is a list': lambda d: mapping(d)['mappings'][0].update(variants=[[0]]),
            'variant is a float': lambda d: mapping(d)['mappings'][0].update(variants=[0.0]),
            'material out of range': lambda d: mapping(d)['mappings'][0].update(material=4),
            'material missing': lambda d: mapping(d)['mappings'][0].pop('material'),
            'material is boolean': lambda d: mapping(d)['mappings'][0].update(material=True)}
        extensions = {
            'second primitive extension': lambda d: primitive(d)['extensions'].update(KHR_draco_mesh_compression={}),
            'primitive extensions is a list': lambda d: primitive(d).update(extensions=[EXTENSION]),
            'primitive extensions is a number': lambda d: primitive(d).update(extensions=5),
            'extension required': lambda d: d.update(extensionsRequired=[EXTENSION])}
        for code, changes in (('LOOKDEV_GLTF_VARIANTS', variants), ('RIG_GLTF_REFERENCE', references),
                              ('RIG_GLTF_EXTENSION', extensions)):
            for label, change in changes.items():
                with self.subTest(label):
                    self.refuses(self.edited(change), code)

    def test_added_default_material_is_not_a_mapping_target(self):
        def change(document):
            document['meshes'][1]['primitives'][0].pop('material')
            document['meshes'][0]['primitives'][0]['extensions'][EXTENSION]['mappings'][0]['material'] = 4
        self.refuses(self.edited(change), 'RIG_GLTF_REFERENCE')

    def test_instances_cannot_multiply_mappings_without_bound(self):
        path = self.write()
        with patch.object(lookdev_gltf_variants, 'MAX_ASSIGNMENTS', 4):
            self.assertEqual(import_variants(path)[1], looks())
        with patch.object(lookdev_gltf_variants, 'MAX_ASSIGNMENTS', 3):
            with self.assertRaises(RigError):
                validate_variants(product(), looks())
            # The import stops while counting, before it builds the oversized record.
            with patch.object(lookdev_gltf_variants, 'validate_variants'):
                self.refuses(path)

    def test_only_gltf_containers_are_accepted(self):
        path = self.root / 'model.obj'
        path.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
        self.refuses(path, 'RIG_FORMAT')

    def test_mesh_interchange_publishes_and_verifies_the_looks(self):
        for extension in ('glb', 'gltf'):
            with self.subTest(extension):
                manifest = export_mesh(product(), self.root / extension, format=extension, variants=looks())
                self.assertEqual(manifest['material_variants'], NAMES)
                self.assertEqual(validate_export(manifest), manifest)
                self.assertEqual(import_variants(self.root / extension / ('model.' + extension))[1], looks())
        self.assertNotIn('material_variants', export_mesh(product(), self.root / 'plain'))
        with self.assertRaises(RigError) as caught:
            export_mesh(product(), self.root / 'obj', format='obj', variants=looks())
        self.assertEqual(caught.exception.report['code'], 'MODEL3D_EXPORT_LOSS')
        with self.assertRaises(RigError):
            validate_export(dict(manifest, format='obj', files={
                'model.obj': manifest['files']['model.gltf'], 'materials.mtl': manifest['files']['model.gltf']}))

    def test_mesh_interchange_refuses_an_encoding_that_changed_the_looks(self):
        original = lookdev_gltf_variants.write_variants

        def damaged(document, geometry, variants):
            original(document, geometry, variants)
            document['extensions'][EXTENSION]['variants'].reverse()
        with patch.object(lookdev_gltf_variants, 'write_variants', damaged), \
                self.assertRaises(RigError) as caught:
            export_mesh(product(), self.root / 'damaged', variants=looks())
        self.assertEqual(caught.exception.report['code'], 'MODEL3D_EXPORT_ROUNDTRIP')
        self.assertFalse((self.root / 'damaged').exists())

    def skinned(self):
        rig = fixture(str(self.root))
        rig.geometry.materials += [dict(name='Night skin'), dict(name='Gold skin')]
        count = len(rig.geometry.materials)
        mapping = {mesh.id: {0: mesh.material, 1: count - 2, 2: count - 1} for mesh in rig.geometry.meshes}
        path = self.root / 'skinned.glb'
        variants = MaterialVariants(['day', 'night', 'gold'], mapping)
        export_gltf(rig, path, variants=variants)
        return rig, variants, path

    def test_skinned_character_keeps_its_skeleton_clips_and_looks(self):
        rig, variants, path = self.skinned()
        model, found = import_variants(path)
        self.assertEqual(found, variants)
        self.assertEqual(set(model.weights), set(rig.weights))
        self.assertEqual(len(model.skeleton['bones']), len(rig.skeleton['bones']))
        self.assertEqual(len(model.clips), len(rig.clips))

    @unittest.skipUnless(KHRONOS, 'Install Node and tools/rig for the independent Khronos validator.')
    def test_khronos_validator_reports_no_errors_or_warnings(self):
        paths = [self.write('a.glb'), self.write('b.gltf'), self.skinned()[2]]
        for path in paths:
            with self.subTest(path.name):
                report = validate_gltf(path)
                self.assertTrue(report['ok'], report['issues'])
                self.assertEqual((report['issues']['numErrors'], report['issues']['numWarnings']), (0, 0), report['issues'])
                self.assertIn(EXTENSION, report['info']['extensionsUsed'])
                self.assertNotIn('IGNORED', json.dumps(report['issues']))

    def test_independent_decoder_reads_the_same_looks(self):
        from pygltflib import GLTF2
        gltf = GLTF2().load(str(self.write()))
        self.assertEqual([item['name'] for item in gltf.extensions[EXTENSION]['variants']], NAMES)
        self.assertEqual(gltf.meshes[1].primitives[0].extensions[EXTENSION]['mappings'], [{'material': 3, 'variants': [2]}])


if __name__ == '__main__':
    unittest.main()
