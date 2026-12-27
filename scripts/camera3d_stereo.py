"""Validate stereo and panorama contracts offline."""
import argparse
import json
import sys

import camera3d_stereo_contracts as contracts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities')
    validate = commands.add_parser('validate')
    validate.add_argument('--file', required=True)
    args = parser.parse_args(argv)
    if args.command == 'capabilities':
        print(json.dumps({'validation': {'schema_version': 1,
                                      'kinds': ['stereo-camera-rig', 'pano360-spec'],
                                      'max_pixels': contracts.MAX_PIXELS}}))
        return 0
    try:
        value = contracts.load(args.file)
    except (OSError, ValueError, RecursionError) as exc:
        print('Validation failed: ' + str(exc), file=sys.stderr)
        return 1
    print(json.dumps({'valid': True, 'kind': value['kind'], 'schema_version': 1}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
