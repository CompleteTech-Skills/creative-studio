"""Create an immutable, single-shot Scene3D camera revision."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from director_scene_publish import publish_scene
from rig_errors import decode_json
from scene3d_contracts import canonical_bytes, load_project, require, validate_document


def _sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _write(root, path, value):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(canonical_bytes(value))


def _shot_reference(shot, path, digest):
    return dict(id=shot['id'], version=shot['version'], path=path,
                sha256=digest, kind='scene3d-shot')


def revise_camera(source, destination, shot_id, expected_project_sha256, transform):
    """Publish a fresh project directory with one exact shot camera override.

    ``expected_project_sha256`` is the SHA-256 of the actual project.json bytes.
    ``transform`` uses the Scene3D typed translation/rotation/scale/pivot fields.
    """
    source, destination = Path(source), Path(destination)
    source_root = source.resolve(strict=True)
    resolved_destination = destination.resolve(strict=False)
    require(not resolved_destination.is_relative_to(source_root),
            'Destination must be outside the source project.', 'DIRECTOR_CAMERA_DESTINATION')
    require(isinstance(expected_project_sha256, str) and
            len(expected_project_sha256) == 64 and
            all(c in '0123456789abcdef' for c in expected_project_sha256),
            'Expected project SHA-256 must be 64 lowercase hexadecimal characters.')
    bundle = load_project(source)
    project_path = source / 'project.json'
    require(_sha(project_path) == expected_project_sha256,
            'Expected project digest is stale or does not match project.json.', 'DIRECTOR_CAMERA_STALE')
    shots = [(path, doc) for path, doc in bundle['documents'].items()
             if doc['kind'] == 'scene3d-shot' and doc['id'] == shot_id]
    require(len(shots) == 1, 'Shot identity must select exactly one project shot.')
    old_path, authored = shots[0]
    candidate = deepcopy(authored)
    candidate['camera_overrides'] = dict(authored['camera_overrides'], transform=deepcopy(transform))
    shot = validate_document(candidate, 'shot')
    major, minor, patch = map(int, authored['version'].split('.'))
    shot['version'] = f'{major}.{minor}.{patch + 1}'
    new_path = f"shots/{shot['id']}-{shot['version']}.json"
    require(new_path not in bundle['inventory'], 'Camera revision path already exists.')

    old_ref = next((ref for ref in bundle['project']['shots']
                    if ref['path'] == old_path and ref['id'] == authored['id']), None)
    require(old_ref is not None, 'Selected shot is not registered in the project.')

    def assemble(stage):
        stage = Path(stage)
        for relative, record in bundle['inventory'].items():
            payload = (source / relative).read_bytes()
            require(hashlib.sha256(payload).hexdigest() == record['sha256'],
                    'Project input changed after admission: ' + relative, 'DIRECTOR_CAMERA_INPUT_CHANGED')
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)

        _write(stage, new_path, shot)
        new_ref = _shot_reference(shot, new_path, _sha(stage / new_path))
        project = deepcopy(bundle['project'])
        project['shots'] = [new_ref if ref == old_ref else ref
                            for ref in project['shots']]
        # Keep the prior shot reference when existing render or evidence
        # manifests still bind it; the project shot inventory gets the new ref.
        project['dependency_lock'].append(deepcopy(new_ref))
        _write(stage, 'project.json', project)

        verified = load_project(stage)
        require(verified['documents'][new_path]['camera_overrides']['transform'] == transform,
                'Reopened camera override differs from requested transform.')
        return dict(shot_id=shot['id'], frames=dict(start=0, end=shot['duration_frames']),
                    source_project_sha256=expected_project_sha256,
                    project_sha256=_sha(stage / 'project.json'), shot_revision=new_ref)

    return publish_scene(destination, 'director-camera-revision-', assemble)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--destination', required=True, type=Path)
    parser.add_argument('--shot', required=True)
    parser.add_argument('--expected-project-sha256', required=True)
    parser.add_argument('--transform', required=True, type=Path,
                        help='JSON object with translation, rotation, scale and optional pivot')
    args = parser.parse_args(argv)
    transform = decode_json(args.transform.read_bytes())
    print(json.dumps(revise_camera(args.source, args.destination, args.shot,
                                   args.expected_project_sha256, transform), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
