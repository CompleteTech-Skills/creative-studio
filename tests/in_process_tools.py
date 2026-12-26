"""Run hatch.py's helper scripts inside the test process, without hiding process bugs.

hatch.execute normally starts one Python process per helper script. Starting a
process is slow on Windows, so the bundled example workflows call the same script
files here instead. Each call behaves like a new process where it matters:

- the script file runs as __main__ with its own argument list and with freshly
  imported repository modules, so state cannot travel between calls;
- standard output, standard error, sys.exit values and uncaught exceptions become
  the CompletedProcess that hatch.execute already checks;
- process-wide state that a separate process would have thrown away must be
  unchanged afterwards, otherwise the call fails.

The real process boundary stays covered by the other workflow tests, and
test_in_process_tools compares both ways file by file.
"""
import contextlib
import io
import os
from pathlib import Path
import runpy
import subprocess
import sys
import threading
import traceback
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

import hatch

SCRIPTS = Path(hatch.__file__).resolve().parent
TESTS = Path(__file__).resolve().parent


def _repository_modules():
    """Imported modules that come from scripts/ or tests/."""
    folders = {os.path.normcase(folder) for folder in (SCRIPTS, TESTS)}
    return {name: module for name, module in list(sys.modules.items())
            if name not in ('__main__', '__mp_main__') and getattr(module, '__file__', None)
            and os.path.normcase(os.path.dirname(os.path.abspath(module.__file__))) in folders}


def _process_state():
    return {'working directory': os.getcwd(), 'environment': dict(os.environ),
            'threads': sorted(thread.name for thread in threading.enumerate()),
            'Pillow pixel limit': Image.MAX_IMAGE_PIXELS,
            'recursion limit': sys.getrecursionlimit(), 'exception hook': sys.excepthook}


def _exit_code(value, errors):
    if value is None:
        return 0
    if isinstance(value, int):
        return value
    print(value, file=errors)
    return 1


def run_script(command, **options):
    """Stand in for the one subprocess.run call shape that hatch.execute uses."""
    if options != {'capture_output': True, 'text': True, 'encoding': 'utf-8'}:
        raise AssertionError('unsupported subprocess options: ' + repr(options))
    executable, script, *arguments = command
    script = Path(script).resolve()
    if executable != sys.executable or script.parent != SCRIPTS or not script.is_file():
        raise AssertionError('only helper scripts of this repository can run in-process: ' + repr(command))
    output, errors = (io.TextIOWrapper(io.BytesIO(), encoding='utf-8', newline='\n', write_through=True)
                      for _ in range(2))
    before, imported = _process_state(), _repository_modules()
    argv, path = sys.argv, sys.path
    search = [entry for entry in path if Path(entry or '.').resolve() not in (SCRIPTS, TESTS)]
    code = 0
    try:
        for name in imported:
            del sys.modules[name]
        sys.argv, sys.path = [str(script), *arguments], [str(SCRIPTS), *search]
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            try:
                runpy.run_path(str(script), run_name='__main__')
            except SystemExit as exc:
                code = _exit_code(exc.code, errors)
            except Exception:
                traceback.print_exc()
                code = 1
    finally:
        sys.argv, sys.path = argv, path
        for name in _repository_modules():
            del sys.modules[name]
        sys.modules.update(imported)
    after = _process_state()
    leaked = [key for key in before if before[key] != after[key]]
    if leaked:
        raise AssertionError(script.name + ' changed process state: ' + ', '.join(leaked))
    texts = [stream.buffer.getvalue().decode('utf-8') for stream in (output, errors)]
    return subprocess.CompletedProcess(command, code, *texts)


def in_process_scripts():
    """Within this context hatch.execute runs helper scripts in this process."""
    return patch.object(hatch, 'subprocess', SimpleNamespace(run=run_script))
