import importlib.util
import json
import shlex
import tempfile
import unittest
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('skillevaluator_ci', ROOT / 'scripts/skillevaluator_ci.py')
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


def relative_posix(path, root):
    return path.relative_to(root).as_posix()


def report(status='failed'):
    incomplete = ['skillspector'] if status == 'incomplete' else []
    passed = status == 'passed'
    counts = dict(errors=0, warnings=0, critical_count=0, high_count=0, medium_count=0, low_count=0)
    result = dict(validator='Security Scan', passed=passed, status=status, incomplete_scans=incomplete, summary=counts)
    if incomplete:
        result.update(scanners={'skillspector': '1'}, reported_incomplete_scans=incomplete)
    return dict(overall_passed=passed, overall_status=status, incomplete_scans=incomplete, total_validators=1,
                total_errors=0, total_warnings=0, severity_counts={k: 0 for k in ('critical','high','medium','low')}, results=[result])


class SkillEvaluatorCI(unittest.TestCase):
    def test_windows_relative_paths_use_forward_slashes(self):
        root = PureWindowsPath('C:/checkout')
        path = root / 'examples/keep/c'
        self.assertEqual(relative_posix(path, root), 'examples/keep/c')

    def test_workflow_installs_security_extra(self):
        workflow = (ROOT / '.github/workflows/skillevaluator.yml').read_text(encoding='utf-8')
        install = next(line.strip().removeprefix('run: ') for line in workflow.splitlines()
                       if line.strip().startswith('run: python -m pip install '))
        self.assertIn('skillevaluator[security]==1.5.0', shlex.split(install))

    def test_results_and_exit_must_agree(self):
        for status in ('passed', 'failed', 'incomplete'):
            ci.validate_report(report(status), 0 if status == 'passed' else 1)
        with self.assertRaises(ValueError):
            ci.validate_report(report('failed'), 0)
        with self.assertRaises(ValueError):
            ci.validate_report(report('failed'), 2)
        broken = report('failed')
        broken['results'][0]['passed'] = True
        with self.assertRaises(ValueError):
            ci.validate_report(broken, 1)
        broken = report('incomplete')
        del broken['results'][0]['reported_incomplete_scans']
        with self.assertRaises(ValueError):
            ci.validate_report(broken, 1)

    def test_required_formats_and_sarif(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / 'scan.json').write_text(json.dumps(report()))
            (directory / 'scan.md').write_text('report')
            with self.assertRaises(ValueError):
                ci.read_reports(directory, 'scan', 1)
            (directory / 'scan.sarif.json').write_text(json.dumps({'version':'2.1.0', 'runs':[]}))
            ci.read_reports(directory, 'scan', 1)
            (directory / 'scan.sarif.json').write_text('{}')
            with self.assertRaises(ValueError):
                ci.read_reports(directory, 'scan', 1)

    def test_copy_excludes_only_requested_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'source'
            for path in ('SKILL.md', 'examples/rig-3d/a', 'examples/production-pilot/b', 'examples/keep/c'):
                p = root / path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(path)
            target = Path(tmp) / 'hatch-pet'
            ci.copy_security_tree(root, target)
            self.assertEqual(sorted(relative_posix(p, target) for p in target.rglob('*') if p.is_file()), ['SKILL.md', 'examples/keep/c'])


if __name__ == '__main__':
    unittest.main()
