"""Inspect Geometry Nodes support and validate geonodes documents (read-only).

``capabilities`` reports with or without Blender. It looks for the executable and
asks for its version only when called; importing this module starts nothing.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from geonodes_contracts import (CATALOG, KINDS, MAX_DOCUMENT_BYTES, MAX_LINKS, MAX_NODES, NODES,
                                graph_sha256, validate_document)
from rig_errors import RigError, decode_json, read_json, require

VERSION_SECONDS = 30
CATALOG_SECONDS = 180


def _blender(arguments, timeout):
    """Run Blender with fixed arguments and no shell, factory startup or autoexec."""
    # rig_blender.find_blender applies the same lookup but needs NumPy at import.
    value = os.environ.get('HATCH_BLENDER') or shutil.which('blender')
    require(value and Path(value).is_file(), 'RIG_BLENDER_MISSING', 'Install Blender 4.5 LTS and set HATCH_BLENDER.')
    return subprocess.run([str(Path(value).absolute()), '--background', '--factory-startup', '--disable-autoexec', *arguments],
                          capture_output=True, text=True, errors='replace', stdin=subprocess.DEVNULL,
                          timeout=timeout, check=False)


def probe_blender():
    """Return availability and version; an absent or broken Blender is a result, not an error."""
    result = dict(available=False, version=None, catalog_supported=False)
    try:
        completed = _blender(['--version'], VERSION_SECONDS)
    except RigError as exc:
        return dict(result, reason=exc.report['message'])
    except subprocess.TimeoutExpired:
        return dict(result, reason='Blender did not report a version in time.')
    except OSError as exc:
        return dict(result, reason='Blender could not be started: ' + type(exc).__name__)
    match = re.search(r'^Blender (\d+\.\d+\.\d+)', completed.stdout, re.M)
    if completed.returncode or not match:
        return dict(result, reason='Blender did not report a version.')
    version = match[1]
    return dict(available=True, version=version, reason=None,
                catalog_supported=version.startswith(CATALOG.removeprefix('blender-') + '.'))


def verify_catalog():
    """Compare every allowlisted node with the sockets that the real Blender creates."""
    with tempfile.TemporaryDirectory(prefix='hatch-geonodes-') as temporary:
        report = Path(temporary) / 'report.json'
        try:
            completed = _blender(['--python-exit-code', '1', '--python',
                                  str(Path(__file__).with_name('geonodes_probe_worker.py')), '--', str(report)],
                                 CATALOG_SECONDS)
        except subprocess.TimeoutExpired as exc:
            raise RigError('GEONODES_TIMEOUT', 'Blender exceeded the catalog check deadline.', stage='geonodes',
                           retryable=True) from exc
        require(completed.returncode == 0 and report.is_file(), 'GEONODES_PROBE',
                'Blender failed before reporting its node sockets.', stage='geonodes',
                observed=(completed.stderr + completed.stdout)[-4000:])
        return read_json(report)


def capabilities():
    return dict(schema_version=1, catalog=CATALOG, blender=probe_blender(),
                jsonschema=importlib.util.find_spec('jsonschema') is not None,
                documents=list(KINDS), node_types=sorted(NODES),
                limits=dict(nodes=MAX_NODES, links=MAX_LINKS, document_bytes=MAX_DOCUMENT_BYTES),
                implemented=['contract-validation', 'preset-resolution', 'catalog-verification'],
                not_implemented=['graph-compilation', 'mesh-evaluation', 'export'], network_calls=False)


def validate_file(path):
    with Path(path).open('rb') as stream:
        payload = stream.read(MAX_DOCUMENT_BYTES + 1)
    document = validate_document(decode_json(payload, max_bytes=MAX_DOCUMENT_BYTES))
    result = dict(ok=True, kind=document['kind'], id=document['id'], compiled=False)
    graph = document if document['kind'] == 'geonodes-graph' else document.get('graph')
    if graph:
        result.update(graph_sha256=graph_sha256(graph), nodes=len(graph['nodes']), links=len(graph['links']))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    probe = commands.add_parser('capabilities', help='Report the node allowlist and the local Blender, if any.')
    probe.add_argument('--verify-catalog', action='store_true',
                       help='Also compare the allowlist with the installed Blender; fails without a matching one.')
    validate = commands.add_parser('validate', help='Validate a geonodes graph, preset or build receipt.')
    validate.add_argument('--file', required=True, help='Geometry Nodes JSON document.')
    args = parser.parse_args(argv)
    try:
        if args.command == 'validate':
            result = validate_file(args.file)
        else:
            result = capabilities()
            if args.verify_catalog:
                require(result['blender']['catalog_supported'], 'GEONODES_BLENDER',
                        'Catalog verification needs Blender ' + CATALOG.removeprefix('blender-') + '.',
                        stage='geonodes', observed=result['blender'])
                result['catalog_check'] = verify_catalog()
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result.get('catalog_check', {}).get('ok', True) else 1
    except RigError as exc:
        error = exc.report
    except OSError as exc:
        error = dict(code='GEONODES_IO', message=str(exc))
    print(json.dumps(dict(ok=False, error=error), indent=2), file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
