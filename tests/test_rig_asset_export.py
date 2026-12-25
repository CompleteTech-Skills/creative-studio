"""GLB and glTF export: the same model after a real import, complete receipts, safe publication."""
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from PIL import Image

import asset_library_export
from asset_library import AssetLibrary, file_record
from asset_library_contracts import seal
from asset_library_export import ExportPipeline
from asset_library_import import ImportPipeline
from rig_errors import RigError, object_hash
from rig_gltf import GltfBuilder, read_gltf

RIG_GATE = 'interoperability'
ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = Path(os.environ.get('HATCH_GLTF_VALIDATOR_ROOT',
                               ROOT / 'tools/rig/node_modules/gltf-validator'))
CHARACTER = ROOT / 'examples/rig-3d/humanoid/exports/character.glb'
METADATA = dict(description='Authored test geometry', category='geometry', author='Test author',
                publisher='Test author', source_url='local:test-fixture', license='CC0-1.0',
                allowed_uses=['test'], keywords=[], style_refs=[], capabilities=[], review_status='unreviewed')


def identity(name):
    return dict(id=name, namespace='fixtures', library='test-library', slug=name, name=name.title(), kind='prop',
                subtype='mesh', created_at='2026-10-23T00:00:00Z', attribution=name + ' author', owner='Test author')


def png():
    stream = BytesIO()
    Image.new('RGB', (2, 2), 'red').save(stream, format='PNG')
    return stream.getvalue()


def scene():
    """A named, textured triangle under a scaled parent, with a camera and a light."""
    builder = GltfBuilder()
    position = builder.accessor([[0, 0, 0], [1, 0, 0], [0, 1, 0]], 'VEC3', bounds=True)
    coordinates = builder.accessor([[0, 0], [1, 0], [0, 1]], 'VEC2')
    builder.json.update(
        extensionsUsed=['KHR_lights_punctual'],
        extensions=dict(KHR_lights_punctual=dict(lights=[dict(type='point', name='Lämp', intensity=3.5)])),
        cameras=[dict(type='perspective', name='Shot', perspective=dict(yfov=.7, znear=.1, zfar=50.))],
        images=[dict(bufferView=builder.view(png()), mimeType='image/png', name='Paint')],
        textures=[dict(source=0)],
        materials=[dict(name='Red', doubleSided=True, pbrMetallicRoughness=dict(
            baseColorTexture=dict(index=0), roughnessFactor=.1234567890123456))],
        meshes=[dict(name='Wing', primitives=[dict(
            attributes=dict(POSITION=position, TEXCOORD_0=coordinates), material=0)])],
        nodes=[dict(name='Root', children=[1, 2, 3], scale=[1, 2, 3], extras=dict(note='kept')),
               dict(name='Wing node', mesh=0), dict(name='Camera node', camera=0),
               dict(name='Light node', extensions=dict(KHR_lights_punctual=dict(light=0)))],
        scenes=[dict(nodes=[0])], scene=0)
    return builder


@unittest.skipUnless(shutil.which('node') and (VALIDATOR / 'package.json').is_file(),
                     'Requires the pinned offline Khronos glTF validator')
class ExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.license = self.root / 'license.txt'
        self.license.write_text('Engineering test fixture. CC0-1.0.\n', encoding='utf-8')
        self.source = self.root / 'scene.glb'
        scene().write(self.source)
        self.library = AssetLibrary(self.root / 'library', create=True)
        self.reference = self.import_model(self.library, self.source, self.license)
        self.pipeline = ExportPipeline(self.library)
        self.out = self.root / 'out'

    def import_model(self, library, path, license_file, **options):
        return ImportPipeline(library).import_asset(path, identity=identity('model'), version='1.0.0',
                                                    metadata=METADATA, license_file=license_file, **options)

    def register(self, name, payload, *, parents=(), style_refs=(), dependencies=()):
        """Store a GLB without the importer's checks."""
        folder = self.root / ('files-' + name)
        folder.mkdir()
        paths = {'normalized.glb': payload, 'evidence/terms.txt': f'Terms of {name}.\n'.encode()}
        sources = {}
        for index, (path, data) in enumerate(paths.items()):
            sources[path] = folder / str(index)
            sources[path].write_bytes(data)
        model, terms = [file_record(sources[path], path, role)
                        for path, role in zip(paths, ('payload', 'license'))]
        manifest = seal(dict(
            schema_version=1, kind='asset-library-version', identity=identity(name), version='1.0.0',
            files=[model, terms], previews=[], metadata={**METADATA, 'style_refs': list(style_refs)},
            dependencies=[dict(target=target, purpose='test', required=True, origin='authored',
                               relationship='direct', capabilities=[]) for target in dependencies],
            compatibility=dict(coordinate_system='right-handed-y-up-z-forward', unit_scale=1, rig_signature=[],
                               skeleton_signature=[], material_capabilities=[], texture_channels=[],
                               animation_channels=[], renderers=[], formats=['glb'], extensions=[],
                               consumer_capabilities=[]),
            provenance=dict(method='fixture', origin='Test', fixture=True, sources=[model], provider=[], tools=[],
                            parents=list(parents), edits=[], license_evidence=[terms], permissions=[],
                            uncertainty=[]),
            publication=dict(visibility='project-local', distribution='restricted',
                             license_evaluation='evidence-retained', inventory=list(paths),
                             verification='payload-verified', integration='native-reference')))
        return self.library.register(manifest, sources)

    def refused(self, code, reference=None, destination=None, *, pipeline=None, **options):
        """Expect a report with this code, no local path in it, and no leftovers."""
        before = sorted(self.root.iterdir())
        with self.assertRaises(RigError) as caught:
            (pipeline or self.pipeline).export(reference or self.reference, destination or self.out, **options)
        report = caught.exception.report
        self.assertEqual(report['code'], code, report)
        for private in (str(self.root), str(ROOT), tempfile.gettempdir()):
            self.assertNotIn(private, json.dumps(report))
        self.assertEqual(sorted(self.root.iterdir()), before)
        return report

    def test_both_formats_import_again_as_the_same_model(self):
        character = AssetLibrary(self.root / 'character', create=True)
        cases = [(self.library, self.reference, ['geometry', 'materials', 'textures']),
                 (character, self.import_model(character, CHARACTER, self.license, unit_scale=2.),
                  ['geometry', 'materials', 'skins', 'animation', 'morphs'])]
        for number, (library, reference, capabilities) in enumerate(cases):
            stored = library.read_own_file(reference, 'normalized.glb')
            for name, entry, files in (('glb', 'asset.glb', ['asset.glb']),
                                       ('gltf', 'asset.gltf', ['asset.gltf', 'asset.bin'])):
                with self.subTest(model=number, format=name):
                    folder = self.root / f'{name}{number}'
                    receipt = ExportPipeline(library).export(reference, folder, format=name,
                                                             required_capabilities=capabilities)
                    self.assertEqual(receipt['capabilities'], capabilities)
                    self.assertEqual(receipt['entry'], entry)
                    self.assertEqual([item['path'] for item in receipt['inventory']],
                                     [*files, 'licenses/model-1.0.0/license.txt'])
                    self.assertGreater(receipt['checks']['imported']['triangles'], 0)
                    self.assertEqual(receipt['checks']['khronos']['errors'], 0)
                    again = AssetLibrary(self.root / f'again-{name}{number}', create=True)
                    copy = self.import_model(again, folder / entry, folder / 'licenses/model-1.0.0/license.txt')
                    self.assertEqual(again.read_own_file(copy, 'normalized.glb'), stored)
                    if name == 'glb':
                        self.assertEqual((folder / entry).read_bytes(), stored)
        document = json.loads((self.root / 'gltf0/asset.gltf').read_text(encoding='utf-8'))
        self.assertEqual(document['buffers'][0]['uri'], 'asset.bin')
        original = read_gltf(self.source).json
        for key in ('nodes', 'cameras', 'extensions', 'materials', 'meshes', 'images', 'scenes'):
            self.assertEqual(document[key], original[key])

    def test_receipt_covers_every_file_and_credits_every_named_version(self):
        payload = self.source.read_bytes()
        grandparent = self.register('grandparent', payload)
        parent = self.register('parent', payload, parents=[grandparent])
        style = self.register('style', payload)
        part = self.register('part', payload)
        reference = self.register('whole', payload, parents=[parent], style_refs=[style], dependencies=[part, style])
        receipt = self.pipeline.export(reference, self.out)
        saved = json.loads((self.out / 'export.json').read_text(encoding='utf-8'))
        self.assertEqual(saved, receipt)
        self.assertEqual(object_hash({key: value for key, value in saved.items() if key != 'receipt_sha256'}),
                         saved['receipt_sha256'])
        found = [file_record(path, path.relative_to(self.out).as_posix())
                 for path in self.out.rglob('*') if path.is_file() and path.name != 'export.json']
        key = lambda record: (record['path'], record['bytes'], record['sha256'])
        self.assertEqual(sorted(map(key, found)), sorted(map(key, saved['inventory'])))
        self.assertEqual(saved['closure'][0]['reference'], reference)
        self.assertCountEqual([item['reference'] for item in saved['closure']],
                              [reference, parent, grandparent, style, part])
        for item in saved['closure']:
            name = item['reference']['id']
            self.assertEqual((item['name'], item['attribution'], item['author'], item['license']),
                             (name.title(), name + ' author', 'Test author', 'CC0-1.0'))
            self.assertEqual([(self.out / path).read_text() for path in item['license_files']], [f'Terms of {name}.\n'])
        manifest = self.library.inspect(reference)
        for field in ('identity', 'metadata', 'provenance', 'publication', 'compatibility'):
            self.assertEqual(saved[field], manifest[field])
        self.assertFalse(saved['production_approved'])
        self.assertNotIn(str(self.root), json.dumps(saved))

    def test_damaged_or_too_many_named_versions_are_refused(self):
        payload = self.source.read_bytes()
        for field in ('parents', 'style_refs', 'dependencies'):
            with self.subTest(field=field):
                named = self.register('named-' + field.replace('_', '-'), payload)
                reference = self.register('user-' + field.replace('_', '-'), payload, **{field: [named]})
                with patch.object(asset_library_export, 'MAX_CLOSURE', 1):
                    self.refused('LIBRARY_EXPORT_LIMIT', reference)
                with patch.object(asset_library_export, 'MAX_CLOSURE', 2):
                    self.pipeline.export(reference, self.root / field)
                terms = self.library.inspect(named)['files'][1]
                with sqlite3.connect(self.library.database) as database:
                    database.execute('UPDATE blobs SET payload=? WHERE sha256=?', (b'x' * terms['bytes'], terms['sha256']))
                database.close()
                self.refused('LIBRARY_CORRUPT', reference)
        self.refused('LIBRARY_MISSING', {**self.reference, 'version': '9.0.0'})
        self.refused('LIBRARY_HASH', {**self.reference, 'sha256': '0' * 64})
        self.refused('LIBRARY_SCHEMA', {'id': 'model'})

    def test_model_that_import_or_the_validator_refuses_is_not_exported(self):
        wrong_bounds = scene()
        wrong_bounds.json['accessors'][0]['max'] = [9, 9, 9]
        outside = scene()
        outside.json['images'][0] = dict(uri='paint.png')
        unknown = scene()
        unknown.json['extensionsUsed'].append('EXT_unknown')
        for name, builder, code in (('bounds', wrong_bounds, 'ASSET_IMPORT_VALIDATION'),
                                    ('outside', outside, 'LIBRARY_EXPORT_FORMAT'),
                                    ('unknown', unknown, 'ASSET_IMPORT_EXTENSION')):
            path = self.root / (name + '.glb')
            builder.write(path)
            reference = self.register(name, path.read_bytes())
            for format in ('glb', 'gltf'):
                with self.subTest(name=name, format=format):
                    self.refused(code, reference, format=format)
        broken = json.dumps(dict(asset=dict(version='2.0'), buffers=[1])).encode()
        broken += b' ' * (-len(broken) % 4)
        header = struct.pack('<4sIIII', b'glTF', 2, 20 + len(broken), len(broken), 0x4E4F534A)
        self.refused('LIBRARY_EXPORT_FORMAT', self.register('broken', header + broken))
        with patch.dict(os.environ, HATCH_GLTF_VALIDATOR_ROOT=str(self.root / 'missing')):
            self.refused('RIG_VALIDATOR_MISSING')

    def test_size_limits(self):
        size = len(self.library.read_own_file(self.reference, 'normalized.glb'))
        report = self.refused('RIG_LIMIT_SOURCE', pipeline=ExportPipeline(self.library, limits=dict(source_bytes=size - 1)))
        self.assertIn('RIG_LIMIT_SOURCE', report['message'])
        # The library's own reader accepts this one, but import needs more memory for it.
        self.refused('RIG_LIMIT_MEMORY', pipeline=ExportPipeline(self.library, limits=dict(memory_bytes=2 * 1024**2)))
        total = size + self.license.stat().st_size
        with patch.object(asset_library_export, 'MAX_EXPORT_BYTES', total - 1):
            report = self.refused('LIBRARY_EXPORT_LIMIT')
            self.assertEqual((report['expected'], report['observed']), (total - 1, total))
        with patch.object(asset_library_export, 'MAX_EXPORT_BYTES', total):
            self.pipeline.export(self.reference, self.out)

    def test_changed_data_or_files_are_never_published(self):
        original = ExportPipeline._model

        def rename_node(name, runtime, source):
            entry, files = original(name, runtime, source)
            return entry, {**files, entry: files[entry].replace(b'Wing node', b'Wind node')}

        def move_vertex(name, runtime, source):
            entry, files = original(name, runtime, source)
            return entry, {**files, 'asset.bin': b'\1' + files['asset.bin'][1:]}

        for change in (rename_node, move_vertex):
            with self.subTest(change=change.__name__), patch.object(ExportPipeline, '_model', staticmethod(change)):
                self.refused('LIBRARY_EXPORT_LOSS', format='gltf')
        check = ExportPipeline._import_again
        validate = ImportPipeline.import_asset

        def swap_during_import(importer, source, **options):
            source.with_name('asset.bin').write_bytes(b'\1' + source.with_name('asset.bin').read_bytes()[1:])
            return validate(importer, source, **options)

        def swap_and_restore(importer, source, **options):
            buffer = source.with_name('asset.bin')
            kept = buffer.read_bytes()
            result = swap_during_import(importer, source, **options)
            buffer.write_bytes(kept)
            return result

        for swap in (swap_during_import, swap_and_restore):
            with self.subTest(swap=swap.__name__), patch.object(ImportPipeline, 'import_asset', swap):
                self.refused('LIBRARY_EXPORT_CHANGED', format='gltf')
        for name in ('asset.bin', 'licenses/model-1.0.0/license.txt', 'extra.txt'):
            def swap_afterwards(pipeline, entry, *rest):
                result = check(pipeline, entry, *rest)
                (entry.parent / name).write_bytes(b'swapped')
                return result
            with self.subTest(name=name), patch.object(ExportPipeline, '_import_again', swap_afterwards):
                self.refused('LIBRARY_EXPORT_CHANGED', format='gltf')

    def test_requests(self):
        for options, code in ((dict(format='fbx'), 'FORMAT'), (dict(format='blend'), 'FORMAT'),
                              (dict(required_capabilities=['skins']), 'CAPABILITY'),
                              (dict(required_capabilities=['wings']), 'REQUEST'),
                              (dict(required_capabilities='skins'), 'REQUEST'),
                              (dict(runtime_path='missing.glb'), 'RUNTIME'),
                              (dict(runtime_path=None), 'RUNTIME')):
            with self.subTest(options=options):
                report = self.refused('LIBRARY_EXPORT_' + code, **options)
                if code == 'RUNTIME':
                    self.assertIn('normalized.glb', report['message'])
                if code == 'CAPABILITY':
                    self.assertIn('skins', report['message'])
        self.refused('RIG_GLB_HEADER', runtime_path='license.txt')
        receipt = self.pipeline.export(self.reference, self.out, runtime_path='source/model.glb')
        self.assertEqual(receipt['runtime']['path'], 'source/model.glb')
        self.assertEqual((self.out / 'asset.glb').read_bytes(), self.source.read_bytes())
        for arguments in ((self.root,), (self.library, 'x')):
            with self.assertRaises((RigError, TypeError)):
                ExportPipeline(*arguments)
        with self.assertRaises(RigError):
            ExportPipeline(self.library, cancelled=True)

    def test_destination_must_be_new_and_have_a_folder(self):
        folder = self.root / 'mine'
        folder.mkdir()
        (folder / 'user.txt').write_text('kept')
        empty = self.root / 'empty'
        empty.mkdir()
        for destination in (folder, empty, self.license, self.root / 'missing/out', self.license / 'out',
                            self.root / 'a\0b', self.root / 'a\0b/out', self.root / '..', '/', '', None,
                            self.root / ('x' * 300), self.library.root / 'out', self.library.root / 'records/out'):
            with self.subTest(destination=destination):
                report = self.refused('LIBRARY_EXPORT_DESTINATION', destination=destination or os.sep)
                self.assertIsNone(report['asset'])
                self.assertEqual('already exists' in report['message'], destination in (folder, empty, self.license))
        self.assertEqual((folder / 'user.txt').read_text(), 'kept')
        self.assertFalse((self.library.root / 'out').exists())
        for destination in ('', None):
            with self.assertRaisesRegex(RigError, 'destination'):
                self.pipeline.export(self.reference, destination)

    def test_links_in_the_parent_folder_and_the_temporary_folder(self):
        real, link = self.root / 'real', self.root / 'link'
        real.mkdir()
        try:
            link.symlink_to(real, target_is_directory=True)
        except OSError:
            self.skipTest('Links are unavailable')
        with patch.object(tempfile, 'tempdir', str(link)):  # as on macOS, where /var is a link
            self.pipeline.export(self.reference, link / 'out')
        self.assertTrue((real / 'out/export.json').is_file())
        self.assertEqual([path.name for path in real.iterdir()], ['out'])
        dangling = self.root / 'dangling'
        dangling.symlink_to(self.root / 'nowhere')
        self.refused('LIBRARY_EXPORT_DESTINATION', destination=dangling)
        self.assertFalse((self.root / 'nowhere').exists())
        inside = self.root / 'inside'
        inside.symlink_to(self.library.root, target_is_directory=True)
        self.refused('LIBRARY_EXPORT_DESTINATION', destination=inside / 'out')

    def test_file_system_failures_name_no_local_path(self):
        with patch.object(asset_library_export, '_rename_no_replace', side_effect=OSError(28, 'full', str(self.out))):
            self.assertIn('ENOSPC', self.refused('LIBRARY_EXPORT_IO')['message'])
        with patch.object(asset_library_export.tempfile, 'TemporaryDirectory',
                          side_effect=PermissionError(13, 'denied', str(self.out))):
            self.assertIn('EACCES', self.refused('LIBRARY_EXPORT_IO')['message'])
        with patch.object(asset_library_export, 'read_gltf', side_effect=MemoryError):
            self.refused('RIG_LIMIT_MEMORY')
        next((self.library.root / 'records/blobs').iterdir()).unlink()
        self.refused('LIBRARY_DURABILITY')

    def test_two_exports_to_one_name_leave_one_complete_folder(self):
        publish = asset_library_export._publish

        def race(folder, destination):
            destination.mkdir()
            (destination / 'user.txt').write_text('theirs')
            publish(folder, destination)

        with patch.object(asset_library_export, '_publish', race):
            with self.assertRaises(RigError) as caught:
                self.pipeline.export(self.reference, self.out)
        self.assertEqual(caught.exception.report['code'], 'LIBRARY_EXPORT_DESTINATION')
        self.assertEqual([path.name for path in self.out.iterdir()], ['user.txt'])

        both, results = self.root / 'both', []
        barrier = threading.Barrier(2)

        def together(folder, destination):
            barrier.wait(60)
            publish(folder, destination)

        def run(name):
            try:
                results.append(ExportPipeline(AssetLibrary(self.library.root)).export(self.reference, both, format=name))
            except RigError as exc:
                results.append(exc.report['code'])

        with patch.object(asset_library_export, '_publish', together):
            threads = [threading.Thread(target=run, args=(name,)) for name in ('glb', 'gltf')]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(results.count('LIBRARY_EXPORT_DESTINATION'), 1, results)
        winner = next(item for item in results if isinstance(item, dict))
        self.assertEqual(json.loads((both / 'export.json').read_text(encoding='utf-8')), winner)
        self.assertCountEqual([path.relative_to(both).as_posix() for path in both.rglob('*') if path.is_file()],
                              ['export.json', *(item['path'] for item in winner['inventory'])])
        self.assertFalse(list(self.root.glob('.asset-export-*')))

    def test_cancelling_or_killing_an_export_publishes_nothing(self):
        for step in range(3):
            answers = iter([False] * step + [True])
            with self.subTest(step=step):
                self.refused('LIBRARY_EXPORT_CANCELLED',
                             pipeline=ExportPipeline(self.library, cancelled=lambda: next(answers)))
                self.assertIsNone(next(answers, None))
        self.pipeline.cancelled = lambda: False
        self.pipeline.export(self.reference, self.root / 'uncancelled')
        code = ('import json, os, sys\n'
                'import asset_library_export as module\n'
                'module._publish = lambda *_: os._exit(9)\n'
                'module.ExportPipeline(module.AssetLibrary(sys.argv[1])).export(json.loads(sys.argv[2]), sys.argv[3])\n')
        result = subprocess.run([sys.executable, '-c', code, str(self.library.root), json.dumps(self.reference),
                                 str(self.out)], capture_output=True, text=True, timeout=120,
                                env={**os.environ, 'PYTHONPATH': str(ROOT / 'scripts')})
        self.assertEqual(result.returncode, 9, result.stderr)
        self.assertFalse(self.out.exists())
        self.pipeline.export(self.reference, self.out)

    def test_batch_reports_bad_requests_first_and_keeps_finished_exports(self):
        good = dict(reference=self.reference, destination=self.root / 'one')
        for requests in ([], [good] * 9, good, [good, None], [good, dict(reference=self.reference)],
                         [good, {**good, 'formats': 'glb'}], [good, {1: 2}]):
            with self.subTest(requests=requests), self.assertRaises(RigError) as caught:
                self.pipeline.export_batch(requests)
            self.assertEqual(caught.exception.report['code'], 'LIBRARY_EXPORT_REQUEST')
        self.assertFalse((self.root / 'one').exists())
        with self.assertRaises(RigError) as caught:
            self.pipeline.export_batch([good, {**good, 'destination': self.out, 'format': 'usd'}])
        self.assertIn('1 of 2', caught.exception.report['preserved'])
        self.assertTrue((self.root / 'one/export.json').is_file())
        receipts = self.pipeline.export_batch([{**good, 'destination': self.root / name, 'format': name}
                                               for name in ('glb', 'gltf')])
        self.assertEqual([receipt['format'] for receipt in receipts], ['glb', 'gltf'])

    def test_command(self):
        saved = self.root / 'reference.json'
        saved.write_text(json.dumps(self.reference))

        def run(**changes):
            options = {'library': self.library.root, 'reference-file': saved, 'destination': self.out, **changes}
            return subprocess.run([sys.executable, str(ROOT / 'scripts/demonstrate_asset_export.py'),
                                   *(f'--{name}={value}' for name, value in options.items())],
                                  capture_output=True, text=True, timeout=120)

        result = run()
        self.assertEqual(result.returncode, 0, result.stderr)
        for name, report in json.loads(result.stdout).items():
            self.assertTrue((self.out / report['entry']).is_file(), name)
        for changes, code in ((dict(), 2), ({'reference-file': self.root / 'missing'}, 2),
                              ({'destination': self.root / 'other', 'runtime-path': 'missing.glb'}, 1)):
            result = run(**changes)
            self.assertEqual(result.returncode, code, result.stderr)
            self.assertNotIn('Traceback', result.stderr)


if __name__ == '__main__':
    unittest.main()
