"""The in-process helper runner must report whatever a separate process would."""
import contextlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

from fixture_workflow import build_run, hatch
import in_process_tools as tools

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = {'capture_output': True, 'text': True, 'encoding': 'utf-8'}


class InProcessToolTests(unittest.TestCase):
    def script(self, source, *arguments):
        """Run a throwaway helper script both ways through hatch.execute's call shape."""
        with tempfile.TemporaryDirectory(prefix='hatch-in-process-') as td:
            folder = Path(td).resolve()
            (folder / 'helper_state.py').write_text('calls = []\n', encoding='utf-8')
            path = folder / 'example_script.py'
            path.write_text(textwrap.dedent(source), encoding='utf-8')
            with patch.object(tools, 'SCRIPTS', folder):
                return tools.run_script([sys.executable, str(path), *arguments], **OPTIONS)

    def test_exit_codes_output_and_tracebacks_match_a_process(self):
        for source, code, output, errors in (
                ("import sys; print('done', sys.argv[1:], __name__)", 0, "done ['--flag'] __main__\n", ''),
                ("import sys; sys.exit()", 0, '', ''),
                ("import sys; print('oops', file=sys.stderr); sys.exit(3)", 3, '', 'oops\n'),
                ("raise SystemExit('written reason')", 1, '', 'written reason\n'),
                ("import sys; sys.stdout.buffer.write('caf\\u00e9'.encode())", 0, 'caf\u00e9', '')):
            with self.subTest(source=source):
                result = self.script(source, '--flag')
                self.assertEqual((result.returncode, result.stdout, result.stderr), (code, output, errors))
        failed = self.script("raise RuntimeError('broken helper')")
        self.assertEqual(failed.returncode, 1)
        self.assertIn('Traceback', failed.stderr)
        self.assertIn('RuntimeError: broken helper', failed.stderr)

    def test_module_state_does_not_travel_between_calls(self):
        source = "import helper_state; helper_state.calls.append(1); print(len(helper_state.calls))"
        before, arguments, search = tools._repository_modules(), sys.argv, list(sys.path)
        self.assertEqual([self.script(source).stdout for _ in range(2)], ['1\n', '1\n'])
        self.assertNotIn('helper_state', sys.modules)
        self.assertEqual(tools._repository_modules(), before)
        self.assertIs(sys.argv, arguments)
        self.assertEqual(sys.path, search)

    def test_changed_process_state_fails_the_call(self):
        for source, restore, leak in (
                ("from PIL import Image; Image.MAX_IMAGE_PIXELS = 7",
                 patch.object(tools.Image, 'MAX_IMAGE_PIXELS', tools.Image.MAX_IMAGE_PIXELS), 'Pillow pixel limit'),
                ("import os; os.environ['HATCH_LEAK_TEST'] = '1'", patch.dict(tools.os.environ), 'environment')):
            with self.subTest(leak=leak), restore:
                with self.assertRaisesRegex(AssertionError, 'example_script.py changed process state: ' + leak):
                    self.script(source)

    def test_only_the_known_call_shape_and_repository_scripts_run(self):
        script = str(tools.SCRIPTS / 'validate_atlas.py')
        for command, options in (([sys.executable, script], {**OPTIONS, 'timeout': 1}),
                                 (['ffmpeg', script], OPTIONS), ([sys.executable, __file__], OPTIONS)):
            with self.subTest(command=command), self.assertRaises(AssertionError):
                tools.run_script(command, **options)

    def test_helper_failure_reaches_the_caller_through_hatch_execute(self):
        with tempfile.TemporaryDirectory(prefix='hatch-in-process-') as td:
            arguments = ('validate_atlas.py', Path(td) / 'missing.webp', '--json-out', Path(td) / 'out.json')
            messages = []
            for context in (tools.in_process_scripts(), patch.object(hatch, 'SCHEMA', hatch.SCHEMA)):
                with context, self.assertRaises(ValueError) as caught:
                    hatch.execute(*arguments)
                messages.append(str(caught.exception))
            self.assertTrue(all(message.startswith('validate_atlas.py: ') for message in messages), messages)
            self.assertEqual(messages[0].strip().splitlines()[-1], messages[1].strip().splitlines()[-1])

    def test_both_ways_write_the_same_files(self):
        with tempfile.TemporaryDirectory(prefix='hatch-in-process-') as td:
            prepared = Path(td).resolve() / 'prepared'
            build_run(prepared, ROOT / 'examples/game-npc.json', validate=False)
            trees = []
            for name, in_process in (('separate', False), ('together', True)):
                run = Path(td).resolve() / name / 'run'  # Same length and shape of path.
                shutil.copytree(prepared, run)
                with tools.in_process_scripts() if in_process else contextlib.nullcontext():
                    hatch.validate(run, hatch.manifest(run))
                trees.append({path.relative_to(run).as_posix(): path.read_bytes().replace(
                    json.dumps(str(run))[1:-1].encode(), b'RUN') for path in run.rglob('*') if path.is_file()})
            separate, shared = trees
            self.assertEqual(sorted(separate), sorted(shared))
            self.assertIn('final/spritesheet.webp', shared)
            # hatch.py itself writes this one, with the time, a random id and hashes of run paths.
            del separate['imagegen-jobs.json'], shared['imagegen-jobs.json']
            self.assertEqual([name for name in separate if separate[name] != shared[name]], [])


if __name__ == '__main__':
    unittest.main()
