"""Offline proposal ownership regression; no model or semantic review is implied."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import decomposition_analysis as analysis
from character_decomposition import create_decomposition, load_decomposition, recompose
from decomposition_fixtures import FIXTURE_ORIGIN, make_fixture


class ProposalOwnershipTests(unittest.TestCase):
    def test_inline_proposals_preserve_visible_pixels_and_failed_revision(self):
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary)
            fixture = make_fixture(home / 'art', 'alpha')
            root = home / 'run'
            create_decomposition(fixture.source, root, fixture=True, origin=FIXTURE_ORIGIN)
            job = analysis.prepare(root, 'external', enabled=True, taxonomy=['detail/marking'])
            source_hash = job['request']['source']['sha256']
            # The lower candidate includes a one-pixel outline on y=30 and
            # another row. The rectangle overlaps four pixels on each row.
            lower = [[30, 30, 37], [31, 30, 37]]
            polygon = [[[33, 30], [36, 30], [36, 32], [33, 32]]]
            highlights = [[19, 4, 5], [76, 90, 91]]
            response = {
                'schema_version': 1, 'kind': 'decomposition-analysis-response',
                'request_sha256': job['job'], 'source_sha256': source_hash, 'status': 'proposed',
                'model': {'provider': 'synthetic-fixture', 'name': 'none', 'version': 'fixture-v1',
                          'files': [], 'identity_evidence': 'Fixture only; no model executed'},
                'annotation': {'schema_version': 1, 'source_sha256': source_hash,
                    'author': 'Fixture author', 'note': 'Mechanical ownership test',
                    'components': [
                        {'id': 'outline', 'name': 'Outline', 'category': 'detail/marking',
                         'z_index': 1, 'mask': {'runs': lower}},
                        {'id': 'front', 'name': 'Front', 'category': 'detail/marking',
                         'z_index': 2, 'mask': {'polygons': polygon}},
                        {'id': 'highlight', 'name': 'Highlight', 'category': 'detail/marking',
                         'z_index': 3, 'mask': {'runs': highlights}}]},
                'evidence': {'execution': 'external-assertion', 'call_id': None,
                    'unavailable_reason': 'Locally constructed fixture', 'elapsed_seconds': None,
                    'cost': None, 'note': 'No provider call'}, 'errors': []}
            receipt = home / 'response.json'
            receipt.write_text(json.dumps(response), encoding='utf-8')
            analysis.ingest(root, job['job'], receipt)
            analysis.apply(root, job['job'])
            manifest = load_decomposition(root)
            by_id = {c['id']: c for c in manifest['components']}
            expected = {
                'outline': {(x, y) for y in (30, 31) for x in range(30, 33)},
                'front': {(x, y) for y in range(30, 33) for x in range(33, 37)},
                'highlight': {(4, 19), (90, 76)},
            }
            with Image.open(root / 'foreground.png') as foreground:
                selected = foreground.convert('RGBA')
            foreground_pixels = {(x, y) for y in range(selected.height) for x in range(selected.width)
                                 if selected.getpixel((x, y))[3]}
            expected['unassigned'] = foreground_pixels - set().union(*expected.values())
            self.assertEqual(set(by_id), set(expected))
            for identifier, points in expected.items():
                with self.subTest(component=identifier), Image.open(root / by_id[identifier]['mask']['path']) as mask:
                    actual = {(x, y) for y in range(mask.height) for x in range(mask.width)
                              if mask.getpixel((x, y))}
                    self.assertEqual(actual, points)
            self.assertEqual(manifest['extensions']['segmentation_diagnostics']['proposal_overlap_pixels'], 8)
            self.assertEqual(by_id['outline']['occlusion']['status'], 'partial')
            self.assertEqual(by_id['outline']['occlusion']['occluded_by'], ['front'])
            self.assertTrue(by_id['outline']['uncertainty'])
            self.assertEqual(selected.getpixel((4, 19))[3], 127)
            self.assertEqual(selected.getpixel((90, 76))[3], 127)
            self.assertEqual(recompose(root, manifest).tobytes(), selected.tobytes())
            self.assertEqual(manifest['validation']['unexpected_overlap_pixels'], 0)
            self.assertEqual(manifest['validation']['gap_pixels'], 0)
            self.assertEqual(manifest['review']['status'], 'pending')
            self.assertTrue(all(c['review']['status'] == 'pending' for c in by_id.values()))
            self.assertTrue(all('reconstruction' not in c['provenance'] for c in by_id.values()))
            self.assertFalse(manifest['analysis']['semantic_model_called'])
            saved = json.loads((root / 'analysis-jobs' / job['job'] / 'response.json').read_text())
            self.assertEqual(saved, response)
            annotation = json.loads((root / manifest['annotation']['path']).read_text())
            self.assertFalse(annotation['extensions']['decomposition_analysis']['semantic_approval'])

            # A new request binds the applied revision. A malformed inline run
            # must not replace it, even though a prior proposal was applied.
            previous = (root / 'decomposition.json').read_bytes()
            prior_annotation = (root / manifest['annotation']['path']).read_bytes()
            prior_masks = {key: (root / component['mask']['path']).read_bytes()
                           for key, component in by_id.items()}
            next_job = analysis.prepare(root, 'external', enabled=True, taxonomy=['detail/marking'], prompt='second request')
            bad = copy.deepcopy(response)
            bad['request_sha256'] = next_job['job']
            bad['annotation']['components'][0]['mask'] = {'runs': [[30, 37, 30]]}
            receipt.write_text(json.dumps(bad), encoding='utf-8')
            with self.assertRaises(ValueError):
                analysis.ingest(root, next_job['job'], receipt)
            self.assertEqual((root / 'decomposition.json').read_bytes(), previous)
            self.assertEqual(load_decomposition(root)['revision'], manifest['revision'])
            self.assertEqual((root / manifest['annotation']['path']).read_bytes(), prior_annotation)
            for key, component in by_id.items():
                self.assertEqual((root / component['mask']['path']).read_bytes(), prior_masks[key])
            self.assertEqual(recompose(root).tobytes(), selected.tobytes())


if __name__ == '__main__':
    unittest.main()
