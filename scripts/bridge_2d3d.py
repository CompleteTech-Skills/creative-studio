#!/usr/bin/env python3
"""Move characters between the 2D and 3D pipelines."""
import argparse
import json
import sys

import bridge_2d_to_3d_cards as cards
from rig_errors import RigError


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    cards.add_parser(commands)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(args.run(args), indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
