#!/usr/bin/env python3
"""Inspect Render3D contracts, freeze native rig sources, and preview saved passes."""
import argparse
import json
from pathlib import Path

from render3d_contracts import Render3DError, load, make_frame_spec
from render3d_snapshot import NativeRigAdapter, Scene3DAdapter, create_snapshot, verify_snapshot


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
    preview = commands.add_parser('preview', help='write a display PNG from one saved render pass')
    preview.add_argument('--request', type=Path, required=True,
                         help='validated Render3D request JSON')
    preview.add_argument('--source', type=Path, required=True,
                         help='saved PNG or EXR pass image')
    preview.add_argument('--pass', dest='pass_name', required=True,
                         choices=('combined', 'albedo', 'normal', 'depth'))
    preview.add_argument('--destination', type=Path, required=True,
                         help='new PNG file path; existing files are refused')
    preview.add_argument('--near', type=float,
                         help='near depth value for depth pass display mapping')
    preview.add_argument('--far', type=float,
                        help='far depth value for depth pass display mapping')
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
        elif args.command == 'preview':
            if (args.near is None) != (args.far is None):
                raise Render3DError('invalid-input', 'Depth preview requires both --near and --far.')
            from render3d_preview import preview as make_preview
            result = make_preview(load(args.request), args.source, args.destination,
                                  pass_name=args.pass_name,
                                  depth_range=None if args.near is None else (args.near, args.far))
        else:
            result = make_frame_spec(load(args.request), args.index, args.snapshot)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except Render3DError as exc:
        print(json.dumps(exc.report, indent=2))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
