"""Offline attribution reports over exact asset library roots."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from asset_library import AssetLibrary, file_record
from asset_library_contracts import seal
from rig_errors import RigError
from asset_library_credits import collect_credits, format_credits


ROOT = Path(__file__).resolve().parents[1]


class AssetLibraryCreditsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.library = AssetLibrary(self.root / 'library', create=True)
        self.template = json.loads((ROOT / 'examples/asset-library-foundation/manifest.json').read_text())

    def register(self, identity, version, *, dependencies=None, parents=None, style_refs=None,
                 attribution='Artist', payload=None):
        manifest = deepcopy(self.template)
        manifest['identity']['id'] = identity
        manifest['identity']['name'] = identity.title()
        manifest['identity']['slug'] = identity
        manifest['identity']['attribution'] = attribution
        manifest['version'] = version
        manifest['dependencies'] = dependencies or []
        manifest['provenance']['parents'] = parents or []
        manifest['metadata']['style_refs'] = style_refs or []
        manifest['metadata'].update(author='Artist', publisher='Studio', license='CC0-1.0',
                                    allowed_uses=['render', 'share'])
        mesh = self.root / f'{identity}-{version}.obj'
        mesh.write_bytes(payload if payload is not None else
                         (ROOT / 'examples/asset-library-foundation/mesh/triangle.obj').read_bytes())
        manifest['files'] = [file_record(mesh, 'mesh/triangle.obj', 'geometry')]
        manifest['provenance']['sources'] = deepcopy(manifest['files'])
        sources = {'mesh/triangle.obj': mesh}
        evidence_file = self.root / 'license.txt'
        evidence_file.write_text('Declared CC0 test evidence')
        evidence_record = file_record(evidence_file, 'source/license.txt', 'license')
        manifest['files'].append(evidence_record)
        manifest['provenance']['license_evidence'] = [deepcopy(evidence_record)]
        sources['source/license.txt'] = evidence_file
        manifest['publication']['inventory'] = [item['path'] for item in manifest['files']]
        return self.library.register(seal(manifest), sources)

    def test_exact_versions_roots_and_shared_dependency_are_deterministic(self):
        texture = self.register('texture', '1.0.0')
        first = self.register('model', '1.0.0', dependencies=[dict(
            target=texture, purpose='shared texture', required=True, origin='imported',
            relationship='direct', capabilities=['base-color'])])
        second = self.register('model', '1.0.1', parents=[first], style_refs=[texture])
        roots = [second, first, second]
        report = collect_credits(self.library, roots)
        self.assertEqual(report, collect_credits(self.library, list(reversed(roots))))
        entries = report['entries']
        model_rows = [row for row in entries if row['identity'] == 'model']
        self.assertEqual({row['version'] for row in model_rows}, {'1.0.0', '1.0.1'})
        self.assertEqual(len([row for row in entries if row['identity'] == 'texture']), 1)
        texture_row = next(row for row in entries if row['identity'] == 'texture')
        self.assertEqual(texture_row['roots'], sorted([
            f"model@1.0.0#{first['sha256']}", f"model@1.0.1#{second['sha256']}"]))
        text = format_credits(report)
        self.assertIn('Artist', text)
        self.assertIn('CC0-1.0', text)
        self.assertIn('shared texture', json.dumps(report))
        self.assertTrue(all(row['evidence'] for row in entries))
        self.assertEqual({row['kind'] for row in report['relationships']},
                         {'dependency', 'parent', 'style'})
        self.assertEqual(report['missing_references'], [])

    def test_missing_optional_source_evidence_is_reported_separately(self):
        root = self.register('bare', '1.0.0')
        report = collect_credits(self.library, [root])
        row = next(item for item in report['entries'] if item['identity'] == 'bare')
        self.assertTrue(row['missing_source_records'])

    def test_corrupt_payload_is_failure_not_missing_declaration(self):
        root = self.register('broken', '1.0.0')
        digest = self.library.inspect(root)['files'][0]['sha256']
        with self.library._connect() as db:
            db.execute('UPDATE blobs SET payload=? WHERE sha256=?', (b'changed', digest))
        with self.assertRaises(RigError):
            collect_credits(self.library, [root])


if __name__ == '__main__':
    unittest.main()
