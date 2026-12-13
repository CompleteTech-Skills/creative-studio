"""Exercise external assertion lineage across the offline Hatch workflow."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

from decomposition_fixtures import file_hash

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


class DecompositionFixtureRoundTripTests(unittest.TestCase):
    def hatch(self, run, command, *arguments):
        result = subprocess.run(
            [sys.executable, str(ROOT / 'scripts/hatch.py'), command, '--run-dir', str(run),
             *map(str, arguments)],
            cwd=ROOT, capture_output=True, encoding='utf-8', timeout=60,
        )
        self.assertEqual(result.returncode, 0, f'{command}: {result.stdout}{result.stderr}')
        return json.loads(result.stdout)

    def test_synthetic_external_proposal_survives_correction_and_forward_reuse(self):
        temporary = tempfile.TemporaryDirectory(prefix='hatch-external-fixture-')
        self.addCleanup(temporary.cleanup)
        home = Path(temporary.name)
        source = home / 'robot.png'
        drawing = Image.new('RGBA', (48, 48))
        head_outline = [(16, 8), (31, 8), (35, 15), (30, 21), (17, 21), (12, 15)]
        draw = ImageDraw.Draw(drawing)
        draw.polygon(head_outline, fill=(82, 156, 210, 192))
        draw.rectangle((15, 22, 32, 38), fill=(199, 131, 56, 255))
        drawing.save(source)
        source_hash = file_hash(source)

        run = home / 'reverse'
        created = self.hatch(
            run, 'decompose', '--source', source, '--background', 'alpha', '--fixture-mode',
            '--origin', 'Code-drawn robot for offline workflow testing.',
        )
        self.assertEqual(created['analysis']['mode'], 'manual-pending')
        self.assertEqual([part['category'] for part in created['components']], ['unassigned'])

        job = self.hatch(
            run, 'decompose-analyze', '--analysis-backend', 'external', '--enable-analysis',
            '--analysis-taxonomy', 'anatomy/head',
        )
        self.assertEqual(job['status'], 'awaiting-external')
        self.assertEqual(job['request']['source']['sha256'], source_hash)
        response = {
            'schema_version': 1,
            'kind': 'decomposition-analysis-response',
            'request_sha256': job['job'],
            'source_sha256': source_hash,
            'status': 'proposed',
            'model': {
                'provider': 'synthetic-fixture', 'name': 'none', 'version': 'fixture-v1',
                'files': [], 'identity_evidence': 'The test authored this response without a model.',
            },
            'annotation': {
                'schema_version': 1, 'source_sha256': source_hash,
                'author': 'Synthetic fixture author', 'note': 'Mask from the test drawing.',
                'components': [{
                    'id': 'head', 'name': 'Proposed top panel', 'category': 'anatomy/head',
                    'mask': {'polygons': [[list(point) for point in head_outline]]},
                }],
            },
            'evidence': {
                'execution': 'external-assertion', 'call_id': None,
                'unavailable_reason': 'No provider called for this fixture.',
                'elapsed_seconds': None, 'cost': None, 'note': 'Authored synthetic proposal.',
            },
            'errors': [],
        }
        proposal = home / 'synthetic-response.json'
        proposal.write_text(json.dumps(response), encoding='utf-8')
        self.hatch(run, 'decompose-analysis-ingest', '--job', job['job'], '--receipt', proposal)
        applied = self.hatch(run, 'decompose-analysis-apply', '--job', job['job'])
        self.assertEqual(applied['status'], 'applied')

        desk = self.hatch(run, 'decompose-review-ui', '--destination', home / 'review-desk')
        correction = read_json(Path(desk['receipt_template']))
        head_annotation = next(part for part in correction['annotation']['components'] if part['id'] == 'head')
        self.assertEqual(head_annotation['name'], 'Proposed top panel')
        head_annotation['name'] = 'Robot head'
        correction.update(author='Synthetic fixture reviewer', note='Correct the label in the offline fixture.')
        receipt = home / 'correction.json'
        receipt.write_text(json.dumps(correction), encoding='utf-8')
        reviewed = self.hatch(run, 'decompose-review', '--receipt', receipt)
        self.assertIn('head', reviewed['changed_components'])
        self.assertEqual(reviewed['component_reviews']['head'], 'pending')

        manifest = read_json(run / 'decomposition.json')
        head = next(part for part in manifest['components'] if part['id'] == 'head')
        self.assertEqual(head['name'], 'Robot head')
        self.assertFalse(manifest['analysis']['semantic_model_called'])
        lineage = manifest['extensions']['decomposition_analysis']
        self.assertEqual(lineage, {
            'job': job['job'], 'response_sha256': applied['response_sha256'],
            'model': response['model'], 'evidence': response['evidence'], 'semantic_approval': False,
        })
        with Image.open(run / head['asset']['path']) as cutout:
            self.assertEqual(cutout.mode, 'RGBA')
            self.assertEqual(cutout.getchannel('A').getextrema(), (0, 192))
            self.assertEqual(cutout.tobytes(), drawing.crop((12, 8, 36, 22)).tobytes())
        preview = self.hatch(run, 'decompose-recompose', '--destination', home / 'recomposed')
        with Image.open(preview['recomposition']) as image:
            self.assertEqual(image.size, drawing.size)
            self.assertEqual(image.tobytes(), drawing.tobytes())

        archive = home / 'decomposition.zip'
        exported = self.hatch(run, 'decompose-export', '--destination', archive)
        duplicate = home / 'decomposition-repeat.zip'
        self.hatch(run, 'decompose-export', '--destination', duplicate)
        self.assertEqual(archive.read_bytes(), duplicate.read_bytes())
        restored = home / 'restored'
        imported = self.hatch(restored, 'decompose-import', '--source', archive)
        self.assertEqual(imported['source_package_inventory_sha256'], exported['inventory_sha256'])
        self.assertFalse(imported['accepted'])
        self.assertEqual((restored / manifest['source']['path']).read_bytes(), source.read_bytes())

        forward = home / 'forward'
        prepared = self.hatch(
            restored, 'decompose-prepare', '--destination', forward, '--component', 'head',
            '--operation', 'animate',
        )
        self.assertTrue(prepared['base_review_required'])
        origin = read_json(forward / 'pet_request.json')['decomposition']
        self.assertEqual(origin['source_sha256'], source_hash)
        self.assertTrue(origin['fixture'])
        self.assertEqual(origin['semantic_status'], 'pending')
        self.assertEqual(origin['selected_components'][0]['asset_sha256'], head['asset']['sha256'])
        snapshot = forward / origin['snapshot_path']
        self.assertEqual(read_json(snapshot / 'decomposition.json')['extensions']['decomposition_analysis'], lineage)
        response_path = Path('analysis-jobs', job['job'], 'response.json')
        self.assertEqual(origin['snapshot_files'][response_path.as_posix()], lineage['response_sha256'])
        self.assertEqual(file_hash(snapshot / response_path), lineage['response_sha256'])

        jobs = read_json(forward / 'imagegen-jobs.json')
        by_id = {entry['id']: entry for entry in jobs['jobs']}
        self.assertEqual(by_id['base']['source_origin'], 'import')
        state = by_id['new-state']
        self.assertEqual(state['status'], 'pending')
        self.assertFalse((forward / state['output_path']).exists())
        self.assertNotIn('base_review', jobs)
        self.assertTrue(all('generation_receipt' not in entry for entry in jobs['jobs']))
