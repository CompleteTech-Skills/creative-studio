"""Register/retrieve the real procedural triangle fixture through the library API."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from asset_library import AssetLibrary
from asset_library_contracts import load_manifest
from rig_errors import RigError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True, type=Path,
                        help='New private directory; existing destinations are preserved.')
    args = parser.parse_args()
    example = Path(__file__).resolve().parents[1] / 'examples/asset-library-foundation'
    try:
        payload = (example / 'manifest.json').read_bytes()
    except OSError:
        print(f'{parser.prog}: error [LIBRARY_SOURCE]: Cannot read the bundled fixture manifest; check the installation.',
              file=sys.stderr)
        return 1
    try:
        manifest = load_manifest(payload)
        sources = {f['path']: example / f['path'] for f in manifest['files']}
        library = AssetLibrary(args.destination, create=True)
        reference = library.register(manifest, sources)
        reopened = AssetLibrary(args.destination)
        reopened.resolve(reference)
        actual = {path: hashlib.sha256(reopened.read_file(reference, path)).hexdigest() for path in sources}
    except RigError as exc:
        print(f'{parser.prog}: error [{exc.report["code"]}]: {exc.report["message"]}', file=sys.stderr)
        return 1
    print(json.dumps(dict(schema_version=1, fixture=True, reference=reference,
                          files=actual, payload_verified=True, geometry_validated=False,
                          production_approved=False, source='procedural-engineering-fixture'), indent=2))
    return 0


if __name__ == '__main__': raise SystemExit(main())
