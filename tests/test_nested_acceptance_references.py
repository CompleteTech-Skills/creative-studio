"""Regression coverage for nested acceptance traceability references."""
import json
import tempfile
import unittest
from pathlib import Path

import test_repo_evidence_integrity as evidence


class NestedAcceptanceReferenceTests(unittest.TestCase):
    def test_diagnostics_hide_untrusted_names_and_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            name = 'examples/nested/acceptance.json'
            acceptance = root / name
            acceptance.parent.mkdir(parents=True)
            acceptance.write_text(json.dumps({
                'traceability': [{
                    'artifact_id': 'unsafe-id',
                    'path': '/tmp/private/artifact.json',
                }],
            }), encoding='utf-8')

            problems = evidence.audit_file(root, name, tracked={})

            self.assertEqual(problems, [
                f'{name}: absolute local path',
                f'{name}: missing or invalid reference at traceability[0].path',
            ])
            self.assertNotIn('/tmp/private', '\n'.join(problems))
            self.assertNotIn('unsafe-id', '\n'.join(problems))

    def test_nested_references_resolve_from_acceptance_directory_in_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            name = 'examples/nested/acceptance.json'
            acceptance_dir = root / 'examples/nested'
            acceptance_dir.mkdir(parents=True)
            payload = {
                'traceability': [
                    {'artifact_id': 'local-tracked', 'path': 'artifacts/tracked.json'},
                    {'group': [
                        {'artifact_id': 'root-collision', 'path': 'artifacts/collision.json'},
                        {'artifact_id': 'local-untracked', 'path': 'artifacts/untracked.json'},
                    ]},
                    {'nested': {'artifact_id': 'missing', 'path': 'artifacts/missing.json'}},
                    {'description': 'documentation only', 'path': 'artifacts/ignored.json'},
                ],
            }
            (root / name).write_text(json.dumps(payload), encoding='utf-8')

            artifacts = acceptance_dir / 'artifacts'
            artifacts.mkdir()
            for filename in ('tracked.json', 'collision.json', 'untracked.json'):
                (artifacts / filename).write_text('{}', encoding='utf-8')
            (root / 'examples/artifacts').mkdir()
            (root / 'examples/artifacts/collision.json').write_text('{}', encoding='utf-8')
            tracked = {
                'examples/nested/artifacts/tracked.json': '100644',
                'examples/artifacts/collision.json': '100644',
            }
            expected = [
                f'{name}: missing or invalid reference at traceability[1].value[0][0].path',
                f'{name}: missing or invalid reference at traceability[1].value[0][1].path',
                f'{name}: missing or invalid reference at traceability[2].value[0].path',
            ]

            self.assertEqual(evidence.audit_file(root, name, tracked=tracked), expected)
            self.assertEqual(evidence.audit_file(root, name, tracked=tracked), expected)

            tracked['examples/nested/artifacts/collision.json'] = '100644'
            expected.pop(0)
            self.assertEqual(evidence.audit_file(root, name, tracked=tracked), expected)

            tracked['examples/nested/artifacts/untracked.json'] = '100644'
            expected.pop(0)
            self.assertEqual(evidence.audit_file(root, name, tracked=tracked), expected)

            (artifacts / 'missing.json').write_text('{}', encoding='utf-8')
            tracked['examples/nested/artifacts/missing.json'] = '100644'
            expected.pop(0)
            self.assertEqual(evidence.audit_file(root, name, tracked=tracked), expected)


if __name__ == '__main__':
    unittest.main()
