#!/usr/bin/env python3
"""Plan one shared orthographic camera for turning a 3D character into 2D sprites.

This reads and measures the source; it does not render, compose or publish.
"""
import argparse
import json
from pathlib import Path
import sys

import bridge_2d3d_contracts as contracts
from rig_errors import RigError, object_hash, read_json, require, safe_path


def capabilities():
    profile = read_json(contracts.ROOT / 'profiles' / (contracts.BUILTIN_PROFILE + '.json'))
    return dict(schema_version=1, commands=['capabilities', 'plan'], kinds=sorted(contracts.KINDS),
                sources=['rig', 'model3d'], renders=False,
                views={name: dict(azimuth_deg=azimuth, elevation_deg=elevation, camera_direction=contracts.view_basis(
                    dict(azimuth_deg=azimuth, elevation_deg=elevation))[2])
                       for name, (azimuth, elevation) in contracts.VIEWS.items()},
                supersample=[1, 4], resampling=list(contracts.RESAMPLING),
                builtin_profile=dict(id=profile['id'], sha256=object_hash(profile),
                                     cell_px=[profile['layout']['cell_width'], profile['layout']['cell_height']],
                                     states={state['id']: state['frames'] for state in profile['states']}))


def measure_rig(rig, bindings, counts):
    """Sample every state's clip on the deformed mesh at its sprite frame times."""
    import numpy as np
    from rig_animation import evaluate_animation, validate_animation
    from rig_skeleton import neutral_pose
    from rig_skinning import evaluate_deformation
    missing = sorted({b['clip'] for b in bindings.values() if b['clip'] is not None} - set(rig.clips))
    require(not missing, 'BRIDGE_CLIP', 'The rig has no such clip.', stage='bridge',
            expected=sorted(rig.clips), observed=missing)
    cache = {}

    def measure(name, frames, root_motion):
        clip = rig.clips.get(name)
        times = contracts.sample_times(clip['duration'], frames, clip['loop']) if clip else [0.] * frames
        if clip:
            validate_animation(rig, clip)
        boxes, samples = [], []
        for time in times if clip else times[:1]:
            pose, offset = neutral_pose(rig.skeleton), [0., 0., 0.]
            if clip:
                result = evaluate_animation(rig, clip, time, _validated=True)
                pose = result['pose']
                if root_motion == 'in-place':
                    # Keep the character over its pivot, but keep jumps and crouches.
                    offset = [round(-result['root_motion'][0], 6) + 0., 0., round(-result['root_motion'][2], 6) + 0.]
            points = np.concatenate([mesh['positions'] for mesh in evaluate_deformation(rig, pose).values()]) + offset
            boxes.append([points.min(axis=0).tolist(), points.max(axis=0).tolist()])
            samples.append(dict(time=time, root_offset_m=offset))
        return dict(bounds=contracts.merge_bounds(boxes), frames=samples if clip else samples * frames)

    result = {}
    for state, frames in counts.items():
        binding = bindings[state]
        key = binding['clip'], frames, binding['root_motion']
        if key not in cache:
            cache[key] = measure(*key)
        result[state] = cache[key]
    return result


def _load_rig(spec, root):
    from rig_models import load_rig, rig_signature
    rig = load_rig(safe_path(root, spec['source']['path']))
    return rig, rig_signature(rig.manifest), rig.manifest['source']['fixture']


def _model_bounds(spec, root):
    from model3d_validation import validate_file
    path = safe_path(root, spec['source']['path'], exists=True)
    document = read_json(path)
    require(isinstance(document, dict) and document.get('kind') == 'model3d-asset', 'BRIDGE_SOURCE',
            'A Model3D source must be a model3d-asset document.', stage='bridge')
    report = validate_file(path, root)
    bounds = next(item['inspection']['bounds'] for item in report['geometry']
                  if (item['asset_id'], item['version']) == (document['id'], document['version']))
    return bounds, report['document_sha256'], document['provenance']['fixture']


def plan(spec, root):
    """Validate the spec, measure its source and return the reviewed camera plan."""
    contracts.validate(spec)
    profile = contracts.load_profile_document(spec, root)
    contracts.check_profile(spec, profile)  # Reject bad mappings before loading 3D data.
    counts = {state['id']: state['frames'] for state in profile['states']}
    is_rig = spec['source']['kind'] == 'rig'
    source, observed, fixture = (_load_rig if is_rig else _model_bounds)(spec, root)
    require(observed == spec['source']['sha256'], 'BRIDGE_SOURCE_STALE',
            'The 3D source differs from the one this spec was written for.', stage='bridge',
            expected=spec['source']['sha256'], observed=observed)
    if is_rig:
        measured = measure_rig(source, spec['states'], counts)
    else:
        measured = {name: dict(bounds=source, frames=[dict(time=0., root_offset_m=[0., 0., 0.])] * frames)
                    for name, frames in counts.items()}
    return contracts.build_plan(spec, profile, measured, fixture=fixture)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='describe views, limits and the built-in profile')
    planner = commands.add_parser('plan', help='measure the source and print the shared camera')
    planner.add_argument('--spec', type=Path, required=True)
    planner.add_argument('--root', type=Path, help='directory that the spec paths start from (default: beside the spec)')
    args = parser.parse_args(argv)
    try:
        result = (capabilities() if args.command == 'capabilities'
                  else plan(read_json(args.spec), args.root or args.spec.parent))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        error = exc
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        error = RigError('BRIDGE_INPUT_OR_DEPENDENCY', str(exc), stage='bridge',
                         correction='Inspect the input; planning needs the packages in requirements-rig.txt.')
    print(json.dumps(dict(ok=False, error=error.report), indent=2), file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
