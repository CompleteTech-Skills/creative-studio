"""Offline exports of already recorded studio artifacts."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import reproducible_archive
import studio_provenance_ledger as ledger
from studio_bundle import export_bundle


def target(identifier, stage, output, dependencies=()):
    return dict(id=identifier, stage=stage, depends_on=list(dependencies),
                inputs=['source.txt'], outputs=[output],
                resources=dict(max_memory_bytes=1024, max_seconds=60))


class StudioBundleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.destination = self.root / 'delivery.zip'
        (self.root / 'art').mkdir()
        (self.root / 'records').mkdir()
        (self.root / 'source.txt').write_bytes(b'fixture source')
        Image.new('RGBA', (2, 2), 'red').save(self.root / 'art/atlas.png')
        doc = b'{"asset":{"version":"2.0"}} '
        (self.root / 'art/model.glb').write_bytes(
            struct.pack('<4sIIII', b'glTF', 2, 20 + len(doc), len(doc), 0x4e4f534a) + doc)
        self.atlas = target('atlas', 'production2d', 'art/atlas.png', ['mesh'])
        self.mesh = target('mesh', 'rig', 'art/model.glb')
        self.project = dict(schema_version=1, kind='studio-project', project_id='demo',
                            targets=[self.atlas, self.mesh])
        self.receipts = {'atlas': 'records/atlas.jsonl', 'mesh': 'records/mesh.jsonl'}
        for item in self.project['targets']:
            self.record(item)

    def record(self, item, **kwargs):
        args = dict(request={'target': item['id']}, seed=42, transforms={},
                    references=[dict(path='source.txt', origin='fixture')],
                    outputs=item['outputs'])
        return ledger.record(self.root / self.receipts[item['id']], self.root,
                             **{**args, **kwargs})

    def export(self, include=None):
        return export_bundle(self.project, self.root, self.destination,
                             receipts=self.receipts, include=include)

    def reject(self, reason, include=None):
        with patch.object(reproducible_archive, 'pack', side_effect=AssertionError('unexpected packing')):
            with self.assertRaisesRegex(ValueError, reason):
                self.export(include)
        self.assertFalse(self.destination.exists())

    def test_reproducible_mixed_formats_and_exact_inventory(self):
        with patch.dict(os.environ, SOURCE_DATE_EPOCH='946684801'):
            manifest = self.export()
            first = self.destination.read_bytes()
            self.destination = self.root / 'second.zip'
            self.project['targets'].reverse()
            self.assertEqual(self.export(['atlas', 'mesh']), manifest)
            self.assertEqual(first, self.destination.read_bytes())
        self.assertEqual(manifest['targets'], ['mesh', 'atlas'])
        self.assertEqual(manifest['project_id'], 'demo')
        expected = sorted(['art/model.glb', 'art/atlas.png', *self.receipts.values()])
        self.assertEqual([m['path'] for m in manifest['members']], expected)
        with zipfile.ZipFile(self.destination) as archive:
            self.assertEqual(archive.namelist(), sorted(expected + ['bundle-manifest.json']))
            self.assertEqual(archive.read('bundle-manifest.json'),
                             (json.dumps(manifest, sort_keys=True, separators=(',', ':')) + '\n').encode())
            for member in manifest['members']:
                path = member['path']
                data = archive.read(path)
                self.assertEqual(data, (self.root / path).read_bytes())
                self.assertEqual(archive.getinfo(path).date_time, (2000, 1, 1, 0, 0, 0))
                self.assertEqual(member['size'], len(data))
                self.assertEqual(member['sha256'], hashlib.sha256(data).hexdigest())
                self.assertIs(member['fixture'], True)
                self.assertEqual(member['review_status'], 'unreviewed')
                receipt = self.receipts[member['target']]
                if member['kind'] == 'artifact':
                    self.assertEqual(member['receipt'], receipt)
                    self.assertIn(dict(path=path, sha256=member['sha256']),
                                  json.loads(archive.read(receipt))['outputs'])
                else:
                    self.assertEqual(member['kind'], 'receipt')
                    self.assertEqual(path, receipt)

    def test_selection_does_not_require_or_ship_unselected_builds(self):
        (self.root / 'art/model.glb').unlink()
        del self.receipts['mesh']
        self.reject('mesh')
        self.assertEqual(self.export(['atlas'])['targets'], ['atlas'])
        with zipfile.ZipFile(self.destination) as archive:
            self.assertEqual(archive.namelist(), ['art/atlas.png', 'bundle-manifest.json',
                                                  'records/atlas.jsonl'])

    def test_bad_selection_or_invalid_graph(self):
        for include in ([], ['unknown'], ['atlas', 'atlas'], 'atlas', [None]):
            with self.subTest(include=include):
                self.reject('target', include)
        self.mesh['depends_on'] = ['atlas']
        self.reject('cyclic', ['atlas'])

    def test_missing_and_stale_output_or_reference(self):
        for name in ('art/model.glb', 'source.txt'):
            path = self.root / name
            original = path.read_bytes()
            with self.subTest(name=name):
                path.write_bytes(b'x' * len(original))
                self.reject('STALE_ARTIFACT|SOURCE_MODIFIED')
                path.unlink()
                self.reject('missing|STALE_ARTIFACT|SOURCE_MODIFIED')
                path.write_bytes(original)

    def test_incomplete_wrong_duplicate_and_corrupt_evidence(self):
        self.atlas['outputs'].append('art/second.png')
        (self.root / 'art/second.png').write_bytes(b'other')
        self.reject('art/second.png')
        self.atlas['outputs'].pop()
        self.record(self.atlas)
        self.reject('ambiguous')
        path = self.root / self.receipts['atlas']
        path.write_bytes((self.root / self.receipts['mesh']).read_bytes())
        self.reject('atlas')
        path.write_bytes(path.read_bytes().replace(b'"seed":42', b'"seed":43'))
        self.reject('digest|INVALID_RECORD')

    def test_multi_output_target_includes_every_verified_revision(self):
        self.atlas['outputs'].append('art/second.png')
        (self.root / 'art/second.png').write_bytes((self.root / 'art/atlas.png').read_bytes())
        (self.root / 'import.txt').write_bytes(b'import')
        self.record(self.atlas, outputs=['art/second.png'],
                    references=[dict(path='import.txt', origin='imported')])
        members = self.export(['atlas'])['members']
        self.assertEqual([(m['path'], m['fixture']) for m in members],
                         [('art/atlas.png', True), ('art/second.png', False),
                          ('records/atlas.jsonl', True)])

    def test_rejects_unverified_claims_even_in_valid_ledger(self):
        path = self.root / self.receipts['mesh']
        claims = [
            dict(review={'status': 'approved'}), dict(review={'fixture': False}),
            dict(transforms={'fixture': False}),
            dict(transforms={'nested': [{'review_status': 'approved'}]}),
            dict(transforms={'nested': [{'Review_State': 'APPROVED'}]}),
            dict(transforms={'visual_review': {'accepted': True}}),
            dict(transforms={'visual_review': 'recorded-production-review'}),
            dict(transforms={'visual_review': 'current-fixture-gate'}),
            dict(transforms={'nested': [{'Visual_Review': ' CURRENT-FIXTURE-GATE '}]}),
            dict(transforms={'approval_status': 'reviewed'}),
            dict(transforms={'production_approved': 'true'}),
            dict(transforms={'nested': [{'Production_Artwork_Accepted': ' ACCEPTED '}]}),
            dict(transforms={'base_review': {'canonical_hash': 'a' * 64}}),
            dict(transforms={'semantic_review': ['approved']}),
            dict(transforms={'semantic_status': 'approved'}),
        ]
        for flag in ('production_approved', 'visual_approved', 'production_artwork_approved',
                     'approved_artwork', 'visual_approval', 'production_visual_approval',
                     'artistic_approval', 'semantic_approval', 'review_approval',
                     'grants_approval', 'new_approval_recorded', 'production_art_acceptance',
                     'accepted', 'production_acceptance', 'production_artwork_accepted',
                     'new_production_artwork_accepted', 'production_approval',
                     'production_art_approval', 'artwork_approval', 'human_approval',
                     'licensing_approval', 'production_or_human_approval', 'review_or_production_approval',
                     'artistic_review', 'semantic_review', 'content_review', 'independent_review',
                     'base_review', 'production_review', 'production_visual_review',
                     'caption_review_performed', 'new_visual_review_performed',
                     'reviewed', 'base_reviewed', 'human_review', 'visual_review',
                     'visually_reviewed', 'visual_review_performed'):
            claims.append(dict(transforms={flag: True}))
        for field in ('review_state', 'approval_status', 'approval', 'verdict', 'status'):
            claims.append(dict(transforms={field: 'approved'}))
        for metadata in claims:
            with self.subTest(metadata=metadata):
                path.unlink()
                self.record(self.mesh, **metadata)
                self.assertEqual(ledger.verify(path, self.root)['status'], 'VALID')
                self.reject('review|fixture')

    def test_non_approvals_in_transforms_preserve_unreviewed_status(self):
        (self.root / self.receipts['mesh']).unlink()
        self.record(self.mesh, transforms={'production_approved': False, 'visual_approved': False,
                                           'production_artwork_accepted': False, 'accepted': False,
                                           'artistic_review': 'not-performed', 'base_review': None,
                                           'independent_review': 'pending', 'production_review': 'not-performed',
                                           'content_review': 'Review content before use.',
                                           'semantic_review': ['Check that the pose communicates rest.'],
                                           'review_state': 'pending', 'status': 'complete',
                                           'visual_review': 'pending',
                                           'nested': [{'visual_review': 'not-performed'}],
                                           'approved_props': ['hat']})
        members = self.export(['mesh'])['members']
        self.assertEqual([m['review_status'] for m in members], ['unreviewed', 'unreviewed'])

    def test_fixture_labels_in_transforms_are_reserved_for_any_origin(self):
        path = self.root / self.receipts['mesh']
        for origin in ('generated', 'fixture'):
            for flag in (True, False):
                for transforms in ({'fixture_mode': flag}, {'extras': {'hatchFixture': flag}},
                                   {'nodes': [{'Fixture_Mode': flag}]}, {'HATCHFIXTURE': flag}):
                    with self.subTest(origin=origin, transforms=transforms):
                        path.unlink()
                        self.record(self.mesh, references=[dict(path='source.txt', origin=origin)],
                                    transforms=transforms)
                        self.assertEqual(ledger.verify(path, self.root)['status'], 'VALID')
                        self.reject('unverified fixture', ['mesh'])

    def test_conflicting_or_aliased_reference_origins(self):
        path = self.root / self.receipts['atlas']
        (self.root / 'SOURCE.txt').write_bytes(b'fixture source')
        for source in ('source.txt', 'SOURCE.txt'):
            with self.subTest(source=source):
                path.unlink()
                self.record(self.atlas, references=[dict(path=source, origin='generated')])
                self.reject('conflicting|colliding')

    def test_missing_receipt_and_unbuilt_output(self):
        (self.root / self.receipts['mesh']).unlink()
        self.reject('missing.*mesh.jsonl')
        self.record(self.mesh)
        (self.root / 'art/model.glb').unlink()
        self.reject('missing.*model.glb')

    def test_colliding_paths_and_reserved_manifest(self):
        for name in ('art/ATLAS.png', 'Art/receipt.jsonl', 'BUNDLE-MANIFEST.JSON',
                     'bundle-\u200cmanifest.json', '../outside.jsonl', self.receipts['mesh']):
            with self.subTest(name=name):
                self.receipts['atlas'] = name
                self.reject('collid|reserved|portable|path|duplicate')
        self.mesh['outputs'] = ['ART/atlas.png']
        self.reject('ownership')

    def test_reserved_manifest_references(self):
        for name in ('bundle-manifest.json', 'BUNDLE-MANIFEST.JSON',
                     'bundle-\u200cmanifest.json', 'bundle-manifest.json/source.txt'):
            with self.subTest(name=name):
                source = self.root / name
                source.parent.mkdir(exist_ok=True)
                source.write_bytes(b'old manifest')
                (self.root / self.receipts['atlas']).unlink()
                self.record(self.atlas, references=[dict(path=name, origin='generated')])
                try:
                    self.reject('reserved')
                finally:
                    source.unlink()

    def test_matching_member_references_and_nested_manifest_are_allowed(self):
        nested = 'art/bundle-manifest.json'
        (self.root / nested).write_bytes(b'local source')
        (self.root / self.receipts['atlas']).unlink()
        self.record(self.atlas, references=[dict(path=name, origin='generated')
                                            for name in ('art/model.glb', self.receipts['mesh'], nested)])
        self.assertEqual(self.export()['targets'], ['mesh', 'atlas'])

    def test_rejects_linked_receipts_and_outputs(self):
        for name in ('records/atlas.jsonl', 'art/model.glb'):
            path = self.root / name
            other = path.with_suffix('.original')
            path.rename(other)
            try:
                path.symlink_to(other)
            except (OSError, NotImplementedError):
                other.rename(path)
                continue
            self.reject('link|unsafe')
            path.unlink()
            other.rename(path)

    def test_changed_between_verification_and_copy(self):
        verify = ledger.verify

        def change_after_verification(*args, **kwargs):
            result = verify(*args, **kwargs)
            model = self.root / 'art/model.glb'
            model.write_bytes(b'x' * model.stat().st_size)
            return result

        with patch.object(ledger, 'verify', side_effect=change_after_verification):
            self.reject('changed|STALE_ARTIFACT', ['mesh'])

    def test_reference_changes_between_target_verifications(self):
        verify = ledger.verify
        for name in ('art/model.glb', self.receipts['mesh'], 'source.txt'):
            with self.subTest(name=name):
                source = self.root / name
                original = source.read_bytes()
                replacement = b'x' * len(original)
                source.write_bytes(replacement)
                (self.root / self.receipts['atlas']).unlink()
                self.record(self.atlas, references=[dict(path=name, origin='fixture')])
                source.write_bytes(original)

                def replace_before_atlas(receipt, root):
                    if receipt.name == 'atlas.jsonl':
                        source.write_bytes(replacement)
                    result = verify(receipt, root)
                    self.assertEqual(result['status'], 'VALID')
                    return result

                try:
                    with patch.object(ledger, 'verify', side_effect=replace_before_atlas):
                        self.reject('conflicting.*' + name)
                finally:
                    source.write_bytes(original)

    def test_racing_publisher_keeps_destination_and_cleans_stage(self):
        pack = reproducible_archive.pack
        before = set(self.root.iterdir())

        def competing_write(*args, **kwargs):
            pack(*args, **kwargs)
            self.destination.write_bytes(b'other writer')

        with patch.object(reproducible_archive, 'pack', side_effect=competing_write):
            with self.assertRaises(FileExistsError):
                self.export()
        self.assertEqual(self.destination.read_bytes(), b'other writer')
        self.assertEqual(set(self.root.iterdir()), before | {self.destination})

    def test_pack_uses_private_snapshot_and_preserves_existing_destination(self):
        pack = reproducible_archive.pack
        original = (self.root / 'art/model.glb').read_bytes()

        def change_before_pack(*args, **kwargs):
            (self.root / 'art/model.glb').write_bytes(b'changed')
            (self.root / 'records/mesh.jsonl').unlink()
            return pack(*args, **kwargs)

        with patch.object(reproducible_archive, 'pack', side_effect=change_before_pack):
            self.export()
        with zipfile.ZipFile(self.destination) as archive:
            self.assertEqual(archive.read('art/model.glb'), original)
            self.assertIn('records/mesh.jsonl', archive.namelist())
        previous = self.destination.read_bytes()
        with self.assertRaises(FileExistsError):
            self.export(['atlas'])
        self.assertEqual(self.destination.read_bytes(), previous)


if __name__ == '__main__':
    unittest.main()
