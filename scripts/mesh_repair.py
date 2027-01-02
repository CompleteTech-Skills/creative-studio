"""Validate bounded mesh repair specifications and diagnostic reports."""
from __future__ import annotations

import argparse
import json
import sys

from rig_errors import RigError


def schemas():
    """Return the versioned mesh repair schemas without executing repairs."""
    from mesh_repair_contracts import schemas as contract_schemas
    return contract_schemas()


def capabilities():
    return dict(schema_version=1,
                implemented=['mesh-repair-spec-validation', 'mesh-repair-report-validation',
                             'portable-reference-structure-and-byte-checks',
                             'report-to-spec-semantics'],
                schemas=sorted(schemas()),
                unavailable=['mesh-repair-execution', 'central-schema-registration'],
                network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='Report available mesh repair contracts.')
    validate = commands.add_parser('validate', help='Validate one mesh repair spec or report.')
    validate.add_argument('--file', required=True, help='JSON mesh-repair-spec or mesh-repair-report.')
    validate.add_argument('--structural-only', action='store_true',
                          help='Validate structure and references without reading referenced bytes.')
    args = parser.parse_args(argv)
    try:
        if args.command == 'capabilities':
            result = capabilities()
        else:
            from mesh_repair_contracts import validate_file
            result = validate_file(args.file, structural_only=args.structural_only)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps(dict(ok=False, error=dict(code='MESH_REPAIR_IO', message=str(exc))), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
