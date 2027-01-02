#!/usr/bin/env python3
"""Inspect Render3D contracts, snapshots and verified deliveries; does not render."""
import argparse
import json
from pathlib import Path

from render3d_contracts import Render3DError, load, make_frame_spec, open_regular
from render3d_snapshot import NativeRigAdapter, Scene3DAdapter, create_snapshot, verify_snapshot
from render3d_verify import verify_result
from render3d_archive import archive_render, restore_render
from rig_errors import decode_json


def _json_file(path):
    try:
        with open_regular(path, 32 * 1024**2) as stream:
            return decode_json(stream.read(32 * 1024**2 + 1), max_bytes=32 * 1024**2)
    except (OSError, ValueError) as exc:
        raise Render3DError('invalid-input', 'Could not read a valid JSON document.') from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    validate = commands.add_parser('validate')
    validate.add_argument('file', type=Path)
    snapshot = commands.add_parser('snapshot-rig')
    snapshot.add_argument('--source', type=Path, required=True)
    snapshot.add_argument('--destination', type=Path, required=True)
    scene = commands.add_parser('snapshot-scene')
    scene.add_argument('--source', type=Path, required=True)
    scene.add_argument('--destination', type=Path, required=True)
    verify = commands.add_parser('verify-snapshot')
    verify.add_argument('root', type=Path)
    verify.add_argument('--adapter', choices=('native-rig', 'scene3d'), default='native-rig')
    frame = commands.add_parser('frame')
    frame.add_argument('--request', type=Path, required=True)
    frame.add_argument('--snapshot', type=Path, required=True)
    frame.add_argument('--index', type=int, required=True)
    result = commands.add_parser('verify-result', help='verify delivered payload against its request and snapshot')
    result.add_argument('--request', type=Path, required=True)
    result.add_argument('--result', type=Path, required=True)
    result.add_argument('--delivery', type=Path, required=True)
    result.add_argument('--snapshot', type=Path, required=True)
    result.add_argument('--expected-backend', type=Path, required=True,
                        help='JSON file containing the expected backend identity')
    archive = commands.add_parser('archive', help='archive a completed delivery')
    archive.add_argument('--delivery', type=Path, required=True)
    archive.add_argument('--destination', type=Path, required=True)
    archive.add_argument('--request', type=Path)
    archive.add_argument('--snapshot', type=Path)
    restore = commands.add_parser('restore', help='verify and restore an archive into a new directory')
    restore.add_argument('--archive', type=Path, required=True)
    restore.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'validate':
            value = load(args.file)
            result = dict(valid=True, kind=value['kind'], evidence='contract-only')
        elif args.command == 'snapshot-rig':
            result = create_snapshot(args.source, args.destination, NativeRigAdapter())
        elif args.command == 'snapshot-scene':
            result = create_snapshot(args.source, args.destination, Scene3DAdapter())
        elif args.command == 'verify-snapshot':
            result = verify_snapshot(args.root, Scene3DAdapter() if args.adapter == 'scene3d' else NativeRigAdapter())
        elif args.command == 'verify-result':
            result = verify_result(load(args.request, 'RenderRequest'), load(args.result, 'RenderResult'), args.delivery,
                                   snapshot_root=args.snapshot, expected_backend=_json_file(args.expected_backend))
            result = dict(operation='verify-result', evidence='payload-verified', **result)
        elif args.command == 'archive':
            options = {}
            if args.request is not None:
                options['request'] = _json_file(args.request)
            if args.snapshot is not None:
                options['snapshot_root'] = args.snapshot
            result = dict(operation='archive', status='passed', evidence='payload-verified',
                          **archive_render(args.delivery, args.destination, **options))
        elif args.command == 'restore':
            result = dict(operation='restore', evidence='payload-verified',
                          **restore_render(args.archive, args.destination))
        else:
            result = make_frame_spec(load(args.request), args.index, args.snapshot)
            result = dict(evidence='contract-only', **result)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except Render3DError as exc:
        print(json.dumps(dict(status='failed', **exc.report), indent=2, allow_nan=False))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
