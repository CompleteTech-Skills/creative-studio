"""Register/retrieve the real procedural triangle fixture through the library API."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from asset_library import AssetLibrary, read_source_bytes
from asset_library_contracts import load_manifest
from rig_errors import RigError


def _failure(step, detail, recovery):
    print(f'asset-library demonstration: {step} failed: {detail} {recovery}', file=sys.stderr)
    return 2


def _detail(exc):
    if isinstance(exc, RigError):
        return str(exc)
    if isinstance(exc, OSError):
        return 'the required file or directory could not be accessed'
    return str(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True, type=Path,
                        help='New private directory; existing destinations are preserved.')
    args = parser.parse_args()
    example = Path(__file__).resolve().parents[1] / 'examples/asset-library-foundation'
    try:
        manifest = load_manifest((example / 'manifest.json').read_bytes())
        sources = {f['path']: example / f['path'] for f in manifest['files']}
        for source in sources.values():
            read_source_bytes(source)
    except (RigError, OSError, ValueError) as exc:
        return _failure('read example', _detail(exc),
                        'Check that the checked-in manifest and example files are present and readable, then retry.')
    try:
        if args.destination.exists() or args.destination.is_symlink():
            return _failure('destination', 'the destination is already in use.',
                            'Keep its contents and choose a different new directory.')
        library = AssetLibrary(args.destination, create=True)
    except (RigError, OSError, ValueError) as exc:
        if args.destination.exists() or args.destination.is_symlink():
            return _failure('destination', 'the destination is already in use.',
                            'Keep its contents and choose a different new directory.')
        return _failure('destination', _detail(exc),
                        'Choose a new private directory that you can write to, then retry.')
    try:
        reference = library.register(manifest, sources)
    except (RigError, OSError, ValueError) as exc:
        return _failure('register', _detail(exc),
                        'Check the example inputs against the manifest and choose a new private destination.')
    try:
        reopened = AssetLibrary(args.destination)
        reopened_manifest = reopened.resolve(reference)
    except (RigError, OSError, ValueError) as exc:
        return _failure('reopen', _detail(exc),
                        'Keep the library for inspection and retry with a fresh destination.')
    try:
        expected = {item['path']: item for item in reopened_manifest['files']}
        actual = {}
        for path in sources:
            payload = reopened.read_file(reference, path)
            digest = hashlib.sha256(payload).hexdigest()
            record = expected[path]
            if len(payload) != record['bytes'] or digest != record['sha256']:
                raise RigError('LIBRARY_HASH', 'Reopened payload does not match its manifest bytes.', asset=path)
            actual[path] = digest
    except (RigError, OSError, ValueError, KeyError) as exc:
        return _failure('verify', _detail(exc),
                        'Keep the library for inspection and retry with a fresh destination after checking the example files.')
    print(json.dumps(dict(schema_version=1, fixture=True, reference=reference,
                          files=actual, payload_verified=True, geometry_validated=False,
                          production_approved=False, source='procedural-engineering-fixture'), indent=2))
    return 0


if __name__ == '__main__': raise SystemExit(main())
