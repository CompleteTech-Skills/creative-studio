"""Review desk rendering for saved, source-bound decomposition proposals."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from character_decomposition import create_decomposition
import decomposition_analysis as analysis
from decomposition_fixtures import analysis_response, make_fixture
from decomposition_review import build_review


class DecompositionReviewAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='hatch-review-analysis-')
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)

    def desk(self, name, fixture_name):
        fixture = make_fixture(self.home / (name + '-art'), fixture_name)
        run = self.home / (name + '-run')
        create_decomposition(fixture.source, run, annotations=fixture.annotation,
                             fixture=True)
        result = build_review(run, self.home / (name + '-desk'))
        return run, Path(result['review_ui']).read_text(encoding='utf-8')

    def test_manual_desk_explains_analysis_mode_and_local_execution(self):
        fixture = make_fixture(self.home / 'manual-art', 'cartoon')
        run = self.home / 'manual-run'
        create_decomposition(fixture.source, run, fixture=True)
        result = build_review(run, self.home / 'manual-desk')
        html = Path(result['review_ui']).read_text(encoding='utf-8')
        self.assertIn('Analysis mode:', html)
        self.assertIn('manual-pending', html)
        self.assertIn('Local execution not recorded', html)
        self.assertIn('Selection warnings:', html)

    def test_multiple_character_candidates_are_inspectable_on_source_overlay(self):
        _, html = self.desk('multiple', 'multiple')
        self.assertIn('Multiple characters are unresolved', html)
        self.assertIn('Candidate regions', html)
        self.assertIn('candidate-overlay', html)
        self.assertIn('Saved candidate regions', html)
        self.assertIn("$('zoom').onchange=zoom", html)

    def test_analysis_labels_are_rendered_as_text_in_exported_desk(self):
        fixture = make_fixture(self.home / 'markup-art', 'cartoon')
        annotation = json.loads(fixture.annotation.read_text(encoding='utf-8'))
        annotation['components'][0]['name'] = '<img src=x onerror=alert(1)>'
        fixture.annotation.write_text(json.dumps(annotation), encoding='utf-8')
        run = self.home / 'markup-run'
        create_decomposition(fixture.source, run, annotations=fixture.annotation,
                             fixture=True)
        html = Path(build_review(run, self.home / 'markup-desk')['review_ui']).read_text(encoding='utf-8')
        self.assertIn('\\u003cimg src=x onerror=alert(1)>', html)
        self.assertNotIn('<img src=x onerror=alert(1)>', html)

    def test_externally_asserted_lineage_shows_its_model_and_provider(self):
        fixture = make_fixture(self.home / 'external-art', 'alpha')
        run = self.home / 'external-run'
        create_decomposition(fixture.source, run, fixture=True)
        job = analysis.prepare(run, 'external', enabled=True, taxonomy=['face/region'])
        response = analysis_response(job)
        response['model'].update(provider='fixture-provider', name='fixture-model', version='fixture-v1')
        response['annotation']['components'][0].update(name='<b>Markup label</b>', mask={'runs': [[19, 4, 5]]})
        response_path = self.home / 'response.json'
        response_path.write_text(json.dumps(response), encoding='utf-8')
        analysis.ingest(run, job['job'], response_path)
        analysis.apply(run, job['job'])
        html = Path(build_review(run, self.home / 'external-desk')['review_ui']).read_text(encoding='utf-8')
        self.assertIn('External assertion', html)
        self.assertIn('fixture-provider', html)
        self.assertIn('fixture-model', html)
        self.assertIn('fixture-v1', html)
        self.assertIn('\\u003cb>Markup label\\u003c/b>', html)

    @unittest.skipUnless(os.environ.get('HATCH_DECOMPOSITION_BROWSER_TEST') == '1',
                         'Set HATCH_DECOMPOSITION_BROWSER_TEST=1 for real local Playwright editor validation.')
    def test_overlay_zoom_toggle_does_not_change_downloaded_correction_or_verdict(self):
        from playwright.sync_api import sync_playwright
        _, html = self.desk('toggle', 'multiple')
        # Save the exported artifact for the browser without changing the run.
        desk = self.home / 'toggle-desk'
        (desk / 'review.html').write_text(html, encoding='utf-8')
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, args=['--no-sandbox', '--disable-dev-shm-usage'])
            page = browser.new_page(accept_downloads=True)
            page.goto((desk / 'review.html').as_uri())
            page.wait_for_function("document.querySelector('#live-metrics').textContent.includes('Source foreground:')")
            page.locator('#author').fill('Fixture reviewer')
            page.locator('#note').fill('Inspect saved candidate overlay and correction stability.')
            page.locator('#inspected').check()
            page.locator('#review-note').fill('Inspected source and mask for this fixture.')
            page.locator('#approve').click()

            def download_text():
                with page.expect_download() as handle:
                    page.locator('#download').click()
                download = handle.value
                target = self.home / 'download.json'
                download.save_as(target)
                return target.read_text(encoding='utf-8')

            before = download_text()
            page.locator('#overlay').uncheck()
            page.locator('#overlay').check()
            page.locator('#zoom').select_option('2')
            page.locator('#zoom').select_option('1')
            self.assertEqual(json.loads(download_text()), json.loads(before))
            browser.close()


if __name__ == '__main__':
    unittest.main()
