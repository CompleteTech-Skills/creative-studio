"""Export one exact library asset as GLB and as glTF, each to its own new folder."""
import argparse
import json
from pathlib import Path
import sys

from asset_library import AssetLibrary
from asset_library_export import FORMATS, RUNTIME, ExportPipeline
from rig_errors import RigError, decode_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', required=True, type=Path)
    parser.add_argument('--reference-file', required=True, type=Path,
                        help='JSON file with the exact id, version and sha256 that the import returned.')
    parser.add_argument('--destination', required=True, type=Path, help='New folder; an existing one is refused.')
    parser.add_argument('--runtime-path', default=RUNTIME, help='GLB inside the asset version (default: %(default)s).')
    args = parser.parse_args()
    try:
        reference = decode_json(args.reference_file.read_bytes())
        pipeline = ExportPipeline(AssetLibrary(args.library))
        args.destination.mkdir(mode=0o700)
    except OSError as exc:
        parser.error(f'{exc.filename}: {exc.strerror}')
    try:
        receipts = {name: pipeline.export(reference, args.destination / name, format=name,
                                          runtime_path=args.runtime_path) for name in FORMATS}
    except RigError as exc:
        print(json.dumps(exc.report, indent=2), file=sys.stderr)
        return 1
    print(json.dumps({name: dict(entry=f'{name}/{receipt["entry"]}', checks=receipt['checks'])
                      for name, receipt in receipts.items()}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
