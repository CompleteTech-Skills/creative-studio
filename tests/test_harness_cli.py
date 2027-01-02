"""Fresh-process CLI tests for scripts/harness.py and references/harness-inputs.md."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'harness.py'
GUIDE = ROOT / 'references' / 'harness-inputs.md'
MAX_RECORD_BYTES = 4 * 1024 * 1024


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def _guide_json_examples() -> list[dict]:
    text = GUIDE.read_text(encoding='utf-8')
    blocks = re.findall(r'```json\s*\n(.*?)\n```', text, flags=re.DOTALL)
    return [json.loads(block) for block in blocks]


class HarnessCliTests(unittest.TestCase):
    def _assert_no_path(self, proc: subprocess.CompletedProcess[str], path: Path) -> None:
        raw = str(path)
        resolved = str(path.resolve())
        combined = proc.stdout + '\n' + proc.stderr
        self.assertNotIn(raw, combined)
        self.assertNotIn(resolved, combined)

    def test_capabilities_is_deterministic_and_runs_in_fresh_process(self):
        first = _run('capabilities')
        second = _run('capabilities')
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(first.stdout, second.stdout)
        data = json.loads(first.stdout)
        self.assertEqual(data['contracts'], ['pcb-assembly-spec', 'wire-harness-spec'])
        self.assertEqual(data['commands'], ['capabilities', 'validate'])
        self.assertEqual(data['limits']['record_bytes'], MAX_RECORD_BYTES)
        self.assertFalse(data['optional_heavy_dependencies_required'])
        self.assertFalse(data['network_calls'])
        self.assertIn('contract-validation', data['implemented'])
        self.assertIn('paired-board-pin-validation', data['implemented'])
        self.assertIn('physical-clearance-certification', data['not_implemented'])

    def test_discovery_works_without_numeric_cad_rendering_or_schema_packages(self):
        blocker = (
            "import builtins, sys\n"
            "blocked = {'numpy', 'scipy', 'PIL', 'cv2', 'bpy', 'FreeCAD', 'trimesh', 'matplotlib', 'jsonschema'}\n"
            "real_import = builtins.__import__\n"
            "def guard(name, *args, **kwargs):\n"
            "    top = name.split('.', 1)[0]\n"
            "    if top in blocked:\n"
            "        raise ModuleNotFoundError(f'blocked: {top}', name=top)\n"
            "    return real_import(name, *args, **kwargs)\n"
            "builtins.__import__ = guard\n"
            f"sys.path.insert(0, {str(ROOT / 'scripts')!r})\n"
            "import harness\n"
            "raise SystemExit(harness.main(['capabilities']))\n"
        )
        proc = subprocess.run(
            [sys.executable, '-S', '-c', blocker],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data['contracts'], ['pcb-assembly-spec', 'wire-harness-spec'])

    def test_documented_examples_validate_standalone_and_paired(self):
        examples = _guide_json_examples()
        by_kind = {doc['kind']: doc for doc in examples}
        self.assertIn('pcb-assembly-spec', by_kind)
        self.assertIn('wire-harness-spec', by_kind)
        pcb = by_kind['pcb-assembly-spec']
        harness = by_kind['wire-harness-spec']
        self.assertGreaterEqual(len(pcb['connectors']), 2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcb_path = root / 'board.json'
            harness_path = root / 'harness.json'
            pcb_path.write_text(json.dumps(pcb), encoding='utf-8')
            harness_path.write_text(json.dumps(harness), encoding='utf-8')

            proc_pcb = _run('validate', '--file', str(pcb_path))
            self.assertEqual(proc_pcb.returncode, 0, proc_pcb.stderr)
            self._assert_no_path(proc_pcb, root)
            pcb_result = json.loads(proc_pcb.stdout)
            self.assertTrue(pcb_result['ok'])
            self.assertTrue(pcb_result['contract_valid'])
            self.assertFalse(pcb_result['paired_validation'])
            self.assertTrue(pcb_result['checks']['board_references'])
            self.assertFalse(pcb_result['checks']['connector_and_pin_references'])
            self.assertFalse(pcb_result['checks']['unique_pin_assignments'])
            self.assertFalse(pcb_result['checks']['geometry_built'])
            self.assertFalse(pcb_result['checks']['physical_clearance_checked'])

            proc_solo = _run('validate', '--file', str(harness_path))
            self.assertEqual(proc_solo.returncode, 0, proc_solo.stderr)
            self._assert_no_path(proc_solo, root)
            solo_result = json.loads(proc_solo.stdout)
            self.assertTrue(solo_result['ok'])
            self.assertTrue(solo_result['contract_valid'])
            self.assertFalse(solo_result['paired_validation'])
            self.assertFalse(solo_result['checks']['board_references'])
            self.assertFalse(solo_result['checks']['connector_and_pin_references'])
            self.assertFalse(solo_result['checks']['unique_pin_assignments'])
            self.assertFalse(solo_result['checks']['geometry_built'])
            self.assertFalse(solo_result['checks']['physical_clearance_checked'])

            proc_pair = _run('validate', '--file', str(harness_path), '--boards', str(pcb_path))
            self.assertEqual(proc_pair.returncode, 0, proc_pair.stderr)
            self._assert_no_path(proc_pair, root)
            pair_result = json.loads(proc_pair.stdout)
            self.assertTrue(pair_result['ok'])
            self.assertTrue(pair_result['contract_valid'])
            self.assertTrue(pair_result['paired_validation'])
            self.assertTrue(pair_result['checks']['board_references'])
            self.assertTrue(pair_result['checks']['connector_and_pin_references'])
            self.assertTrue(pair_result['checks']['unique_pin_assignments'])
            self.assertFalse(pair_result['checks']['geometry_built'])
            self.assertFalse(pair_result['checks']['physical_clearance_checked'])

            repeat_pair = _run('validate', '--file', str(harness_path), '--boards', str(pcb_path))
            self.assertEqual(proc_pair.stdout, repeat_pair.stdout)

    def test_rejects_repeated_pin_assignments_and_absent_boards(self):
        examples = _guide_json_examples()
        by_kind = {doc['kind']: doc for doc in examples}
        pcb = by_kind['pcb-assembly-spec']
        harness = by_kind['wire-harness-spec']

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcb_path = root / 'board.json'
            pcb_path.write_text(json.dumps(pcb), encoding='utf-8')

            duplicate = json.loads(json.dumps(harness))
            duplicate['wires'][1]['from'] = dict(duplicate['wires'][0]['from'])
            dup_path = root / 'dup.json'
            dup_path.write_text(json.dumps(duplicate), encoding='utf-8')
            proc_dup = _run('validate', '--file', str(dup_path), '--boards', str(pcb_path))
            self.assertEqual(proc_dup.returncode, 2)
            self._assert_no_path(proc_dup, root)
            dup_err = json.loads(proc_dup.stderr)['error']
            self.assertEqual(dup_err['code'], 'HARNESS_DUPLICATE_PIN')
            self.assertEqual(dup_err['asset'], '/wires/1/from')

            absent = json.loads(json.dumps(pcb))
            absent['connectors'][0]['board_id'] = 'missing_board'
            absent_path = root / 'absent.json'
            absent_path.write_text(json.dumps(absent), encoding='utf-8')
            proc_absent = _run('validate', '--file', str(absent_path))
            self.assertEqual(proc_absent.returncode, 2)
            self._assert_no_path(proc_absent, root)
            absent_err = json.loads(proc_absent.stderr)['error']
            self.assertEqual(absent_err['code'], 'HARNESS_BOARD_REF')
            self.assertEqual(absent_err['asset'], '/connectors/0/board_id')

    def test_rejects_malformed_duplicate_key_nonfinite_and_oversized_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [
                ('malformed.json', b'{bad json', 'RIG_JSON'),
                ('dupkey.json', b'{"kind":"wire-harness-spec","kind":"pcb-assembly-spec"}', 'RIG_JSON_DUPLICATE'),
                ('nan.json', b'{"schema_version":1,"kind":"wire-harness-spec","x":NaN}', 'RIG_NONFINITE'),
            ]
            for name, payload, expected_code in cases:
                with self.subTest(case=name):
                    target = root / name
                    target.write_bytes(payload)
                    proc = _run('validate', '--file', str(target))
                    self.assertEqual(proc.returncode, 2)
                    self._assert_no_path(proc, root)
                    err = json.loads(proc.stderr)['error']
                    self.assertEqual(err['code'], expected_code)
                    self.assertEqual(err['asset'], '--file')

            oversized = root / 'oversized.json'
            oversized.write_bytes(b' ' * (MAX_RECORD_BYTES + 1))
            proc_big = _run('validate', '--file', str(oversized))
            self.assertEqual(proc_big.returncode, 2)
            self._assert_no_path(proc_big, root)
            big_err = json.loads(proc_big.stderr)['error']
            self.assertEqual(big_err['code'], 'HARNESS_LIMIT')
            self.assertEqual(big_err['asset'], '--file')

    def test_rejects_missing_and_nonregular_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / 'does-not-exist.json'
            proc_missing = _run('validate', '--file', str(missing))
            self.assertEqual(proc_missing.returncode, 2)
            self._assert_no_path(proc_missing, root)
            self.assertEqual(json.loads(proc_missing.stderr)['error']['code'], 'HARNESS_IO')
            self.assertEqual(json.loads(proc_missing.stderr)['error']['asset'], '--file')

            proc_dir = _run('validate', '--file', str(root))
            self.assertEqual(proc_dir.returncode, 2)
            self._assert_no_path(proc_dir, root)
            self.assertEqual(json.loads(proc_dir.stderr)['error']['code'], 'HARNESS_IO')
            self.assertEqual(json.loads(proc_dir.stderr)['error']['asset'], '--file')

            examples = _guide_json_examples()
            harness = next(doc for doc in examples if doc['kind'] == 'wire-harness-spec')
            harness_path = root / 'harness.json'
            harness_path.write_text(json.dumps(harness), encoding='utf-8')
            proc_missing_boards = _run('validate', '--file', str(harness_path), '--boards', str(missing))
            self.assertEqual(proc_missing_boards.returncode, 2)
            self._assert_no_path(proc_missing_boards, root)
            self.assertEqual(json.loads(proc_missing_boards.stderr)['error']['code'], 'HARNESS_IO')
            self.assertEqual(json.loads(proc_missing_boards.stderr)['error']['asset'], '--boards')


if __name__ == '__main__':
    unittest.main()
