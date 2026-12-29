import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import studio_pack_regression as regression

METRICS = {'bbox_area_ratio': 1.0, 'palette_distance': 0.2,
           'frame_diff_variance': 0.3, 'mesh_count': 12, 'bone_count': 4}
TOLERANCES = {key: 0.1 for key in METRICS}


def row(identity):
    return {'identity': identity, 'metrics': dict(METRICS),
            'rubric_failures': [], 'provenance_failures': []}


class PackRegressionTests(unittest.TestCase):
    def test_order_and_single_regression(self):
        baseline = [row('b'), row('a'), row('c')]
        current = copy.deepcopy(baseline)
        current[0]['metrics']['palette_distance'] = 0.5
        result = regression.compare_pack(current, baseline, TOLERANCES)
        self.assertEqual(result, regression.compare_pack(current[::-1], baseline[::-1], TOLERANCES))
        self.assertEqual([r['identity'] for r in result['rows']], ['a', 'b', 'c'])
        self.assertEqual([r['status'] for r in result['rows']], ['pass', 'fail', 'pass'])
        self.assertEqual(result['rows'][1]['regressions'], ['palette_distance'])
        self.assertEqual(result['status'], 'fail')
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        table = regression.render_markdown(result)
        self.assertLess(table.index('| a |'), table.index('| b |'))
        self.assertIn('palette_distance', table)

    def test_equality_and_failures(self):
        baseline = row('a'); current = row('a')
        tolerances = {key: 0 for key in METRICS}
        current['metrics']['mesh_count'] += 1
        tolerances['mesh_count'] = 1
        self.assertEqual(regression.compare_pack([current], [baseline], tolerances)['status'], 'pass')
        baseline['metrics']['palette_distance'] = 0.3
        current['metrics']['palette_distance'] = 0.4
        tolerances['palette_distance'] = 0.1
        self.assertEqual(regression.compare_pack([current], [baseline], tolerances)['status'], 'pass')
        current['rubric_failures'] = ['bad edge']
        current['provenance_failures'] = ['stale artifact']
        result = regression.compare_pack([current], [baseline], tolerances)
        self.assertEqual(result['status'], 'fail')
        self.assertIn('stale artifact', regression.render_markdown(result))
        self.assertIn('bad edge', regression.render_markdown(result))

    def test_baseline_failures_are_visible(self):
        baseline = row('a')
        baseline['provenance_failures'] = ['stale baseline']
        result = regression.compare_pack([row('a')], [baseline], TOLERANCES)
        self.assertEqual(result['status'], 'fail')
        self.assertIn('stale baseline', regression.render_markdown(result))

    def test_missing_coverage_in_both_directions(self):
        result = regression.compare_pack([row('new')], [row('old')], TOLERANCES)
        self.assertEqual(result['status'], 'fail')
        self.assertEqual([(r['identity'], r['status']) for r in result['rows']], [('new', 'missing_baseline'), ('old', 'missing_current')])
        self.assertIn('missing_baseline', regression.render_markdown(result))

    def test_reject_invalid_inputs(self):
        for bad in (float('nan'), float('inf'), -float('inf'), True, -1):
            for target in ('current', 'baseline', 'tolerance'):
                current, baseline, tolerance = [row('a')], [row('a')], dict(TOLERANCES)
                if target == 'tolerance': tolerance['bbox_area_ratio'] = bad
                else: (current if target == 'current' else baseline)[0]['metrics']['bbox_area_ratio'] = bad
                with self.subTest(bad=bad, target=target), self.assertRaises(ValueError):
                    regression.compare_pack(current, baseline, tolerance)
        for current, baseline in (([row('a'), row('a')], []), ([], [row('a'), row('a')])):
            with self.assertRaises(ValueError): regression.compare_pack(current, baseline, TOLERANCES)
        invalid = row('x'); invalid['metrics']['bone_count'] = 1.5
        with self.assertRaises(ValueError): regression.compare_pack([invalid], [], TOLERANCES)
        with self.assertRaises(ValueError): regression.compare_pack([row('a')], [row('a')], {})

    def test_reject_surrogates_in_report_text(self):
        for text in ('a\ud800b', 'a\udfffb', 'a\ud83d\ude00b'):
            for key in ('identity', 'rubric_failures', 'provenance_failures'):
                invalid = row('a')
                invalid[key] = text if key == 'identity' else ['valid', text]
                for side in ('current', 'baseline'):
                    inputs = {'current': [row('a')], 'baseline': [row('a')]}
                    inputs[side] = [invalid]
                    with self.subTest(text=ascii(text), key=key, side=side):
                        with self.assertRaisesRegex(ValueError, f'{side} {key}'):
                            regression.compare_pack(**inputs, tolerances=TOLERANCES)

    def test_reject_identities_that_collapse_in_json(self):
        scalar, pair = '\U0001f600', '\ud83d\ude00'
        self.assertNotEqual(scalar, pair)
        self.assertEqual(json.loads(json.dumps([scalar, pair])), [scalar, scalar])
        with self.assertRaisesRegex(ValueError, 'current identity'):
            regression.compare_pack([row(scalar), row(pair)], [row(scalar)], TOLERANCES)

        current = row(scalar)
        current['rubric_failures'] = [scalar]
        report = regression.compare_pack([current], [row(scalar)], TOLERANCES)
        encoded = json.dumps(report, ensure_ascii=False).encode('utf-8')
        self.assertEqual(json.loads(encoded), report)

    def test_markdown_escapes_cells(self):
        current = row('a|b'); current['provenance_failures'] = ['stale | artifact\nnew line']
        table = regression.render_markdown(regression.compare_pack([current], [row('a|b')], TOLERANCES))
        self.assertIn(r'a\|b', table)
        self.assertIn(r'stale \| artifact\\u000anew line', table)

    def test_markdown_distinguishes_whitespace_in_identities(self):
        names = ['fox', 'fox ', ' fox', 'fox  cub', 'fox\tcub',
                 'fox\ncub', 'fox\u00a0cub', r'fox\u0020']
        baseline = [row(name) for name in names]
        current = copy.deepcopy(baseline)
        current[1]['metrics']['mesh_count'] += 1
        result = regression.compare_pack(current, baseline, TOLERANCES)
        cells = {line.split(' | ')[0][2:]: line.split(' | ')[1]
                 for line in regression.render_markdown(result).splitlines()[4:]}
        self.assertEqual(cells['fox'], 'pass')
        self.assertEqual(cells[r'fox\\u0020'], 'fail')
        for encoded in (r'\\u0020fox', r'fox\\u0020\\u0020cub',
                        r'fox\\u0009cub', r'fox\\u000acub',
                        r'fox\\u00a0cub', r'fox\\\\u0020'):
            self.assertEqual(cells[encoded], 'pass')
        self.assertEqual(len(cells), len(names))

    def test_markdown_distinguishes_invisible_characters_in_identities(self):
        names = ['fox', 'fox\u200b', r'fox\u200b', 'fox\x00', 'fox\U000e0061']
        baseline = [row(name) for name in names]
        current = copy.deepcopy(baseline)
        current[1]['metrics']['mesh_count'] += 1
        result = regression.compare_pack(current, baseline, TOLERANCES)
        self.assertEqual([item['identity'] for item in result['rows']], sorted(names))
        table = regression.render_markdown(result)
        self.assertIn('| fox | pass |', table)
        self.assertIn(r'| fox\\u200b | fail |', table)
        self.assertIn(r'| fox\\\\u200b | pass |', table)
        self.assertIn(r'| fox\\u0000 | pass |', table)
        self.assertIn(r'| fox\\U000e0061 | pass |', table)

    def test_markdown_distinguishes_printable_default_ignorables(self):
        for char in '\u034f\u115f\u1160\u17b4\u180b\u180f\u3164\ufe0f\uffa0\U000e0100':
            with self.subTest(char=ascii(char)):
                spelling = char.encode('unicode_escape').decode('ascii')
                baseline = [row('fox'), row('fox' + char), row('fox' + spelling)]
                current = copy.deepcopy(baseline)
                current[1]['metrics']['mesh_count'] += 1
                table = regression.render_markdown(regression.compare_pack(current, baseline, TOLERANCES))
                self.assertIn('| fox | pass |', table)
                self.assertIn(r'| fox\\' + spelling[1:] + ' | fail |', table)
                self.assertIn(r'| fox\\\\' + spelling[1:] + ' | pass |', table)

    def test_markdown_distinguishes_embedded_breaks_from_findings(self):
        def report(rubric, provenance):
            current = row('fox')
            current['rubric_failures'] = [rubric]
            current['provenance_failures'] = provenance
            return regression.render_markdown(regression.compare_pack([current], [row('fox')], TOLERANCES))

        separate = report('bad edge', ['stale'])
        self.assertIn('rubric: bad edge<br>provenance: stale', separate)
        for br in ('\n', '\r', '\r\n', '\x85', '\u2028', '\u2029'):
            with self.subTest(br=br):
                embedded = report('bad edge' + br + 'provenance: stale', [])
                self.assertNotEqual(embedded, separate)
                self.assertNotIn(br, embedded.split('rubric: ')[1].split(' |')[0])
                literal = ''.join(f'\\u{ord(c):04x}' for c in br)
                self.assertNotEqual(embedded, report('bad edge' + literal + 'provenance: stale', []))

    def test_empty_pack_reports_failure_and_no_coverage(self):
        result = regression.compare_pack([], [], TOLERANCES)
        self.assertEqual(json.loads(json.dumps(result)), {'status': 'fail', 'rows': []})
        markdown = regression.render_markdown(result)
        self.assertIn('Overall status: fail', markdown)
        self.assertIn('No rows compared', markdown)

    def test_markdown_treats_supplied_text_as_literal(self):
        current = row('**fox**')
        current['provenance_failures'] = ['<!-- stale source -->', '[bad](url) & `code`']
        result = regression.compare_pack([current, row('fox')], [row('**fox**'), row('fox')], TOLERANCES)
        markdown = regression.render_markdown(result)
        self.assertIn(r'\*\*fox\*\*', markdown)
        self.assertIn('| fox |', markdown)
        self.assertIn(r'&lt;\!\-\- stale source \-\-&gt;', markdown)
        self.assertIn(r'\[bad\]\(url\) &amp; \`code\`', markdown)

    def test_exact_difference_is_reported_when_float_rounds(self):
        current, baseline = row('a'), row('a')
        current['metrics']['frame_diff_variance'] = 1.1
        baseline['metrics']['frame_diff_variance'] = 0.09999999999999999
        limits = dict(TOLERANCES, frame_diff_variance=1.0)
        result = regression.compare_pack([current], [baseline], limits)
        metric = json.loads(json.dumps(result))['rows'][0]['metrics']['frame_diff_variance']
        self.assertTrue(metric['exceeded'])
        self.assertEqual(metric['difference_exact'], '1.00000000000000001')
        self.assertIn('1.00000000000000001, 1.0', regression.render_markdown(result))


if __name__ == '__main__':
    unittest.main()
