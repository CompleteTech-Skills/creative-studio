"""Camera catalog: exact camera versions, which are enabled, and which is active.

Every function returns new documents and changes none that it is given. Files are
only read by load_catalog and only created by export_document.
"""
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import re
import tempfile

from atomic_publish import _rename_no_replace
from camera3d_contracts import (canonical_bytes, load_files, portable_path, references,
                                resource_key, validate)

_VERSION = re.compile(r'(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)')


def _next_version(old, new):
    """Refuse a version that is not above the old one."""
    match = _VERSION.fullmatch(new) if isinstance(new, str) else None
    if match is None:
        raise ValueError('camera3d revision requires an exact semantic version')
    # Without leading zeros, the longer number is the larger one. Python refuses to
    # convert a number of thousands of digits, and a version may hold one.
    def order(numbers):
        return [(len(number), number) for number in numbers.groups()]
    if order(match) <= order(_VERSION.fullmatch(old)):
        raise ValueError('camera3d revision version must increase')


def _copy(value):
    """Copy JSON data; anything else is a ValueError here instead of a TypeError later."""
    canonical_bytes(value)
    return deepcopy(value)


def update_catalog(catalog, version, *, add=None, remove=None, enabled=None, active=...,
                   referenced=None):
    """Return the next catalog version with one camera added, removed, or other choices.

    add, remove, active and the entries of enabled are exact references to camera
    documents. None leaves enabled as it is; active=None clears the active camera.
    remove also takes the camera out of enabled and active. It needs referenced: every
    reference that the shots and rigs of the project use, without those of the catalog
    itself. An empty list says that nothing uses a camera, and is not checked.
    """
    validate(catalog, 'catalog')
    _next_version(catalog['version'], version)
    result = deepcopy(catalog)
    result['version'] = version
    if add is not None:
        result['cameras'].append(_copy(add))
        validate(result, 'catalog')
    if remove is not None:
        if remove not in result['cameras']:
            raise ValueError('camera3d cannot remove a camera reference that is not in the catalog')
        if not isinstance(referenced, (list, tuple)):
            raise ValueError('camera3d removal requires a list of the references that the project uses')
        used = set()
        for reference in referenced:
            if (not isinstance(reference, dict)
                    or any(not isinstance(reference.get(key), str) for key in ('kind', 'id', 'version'))):
                raise ValueError('camera3d malformed project reference')
            used.add(resource_key(reference))
        # Another path or hash for the same version still counts as use.
        if resource_key(remove) in used:
            raise ValueError('camera3d cannot remove a camera that a shot or rig uses')
        result['cameras'].remove(remove)
        result['enabled'] = [reference for reference in result['enabled'] if reference != remove]
        if result['active'] == remove:
            result['active'] = None
    if enabled is not None:
        result['enabled'] = _copy(enabled)
    if active is not ...:
        result['active'] = _copy(active)
    return validate(result, 'catalog')


def load_catalog(root, catalog):
    """Check every file that a catalog names, also through other documents.

    Paths are relative to root. Native camera documents are opened, validated and
    followed. Files of other owners, such as scenes, are only hashed; a legacy 2D shot
    is opened too.
    """
    validate(catalog, 'catalog')
    documents, resources = load_files(root, references(catalog), follow=True)
    hashed_only = sum(not kind.startswith('camera3d-') and kind != 'hatch-production-shot'
                      for kind, _, _ in resources)
    return dict(documents=documents, files_checked=len(resources), files_hashed_only=hashed_only)


def revise_camera(camera, version, *, name=None, transform=None, optics=None, new_id=None):
    """Return a newer version of a camera, or a copy under new_id with any version.

    transform replaces the whole local transform, optics the whole optics reference.
    Parent, constraints, animation and provenance stay as they are.
    """
    validate(camera, 'camera')
    if new_id is None:
        _next_version(camera['version'], version)
    elif new_id == camera['id']:
        raise ValueError('camera3d duplication requires a new stable ID')
    result = deepcopy(camera)
    result['version'] = version
    if new_id is not None:
        result['id'] = new_id
    if name is not None:
        result['metadata']['name'] = name
    if transform is not None:
        result['transform'] = _copy(transform)
    if optics is not None:
        result['optics'] = _copy(optics)
    return validate(result, 'camera')


def resolve_camera(camera, optics, *, overrides=None, override_optics=None):
    """Return the camera and optics that one shot uses, after its own overrides.

    overrides holds a transform, an optics reference or both, as a binding does. The
    optics document of that reference is override_optics. Documents are matched to
    references by ID and version only: a reference holds the hash of a file, so load the
    documents with load_catalog or load_registry, which check it.
    """
    validate(camera, 'camera')
    validate(optics, 'optics')
    overrides = {} if overrides is None else overrides
    if not isinstance(overrides, dict) or set(overrides) - {'transform', 'optics'}:
        raise ValueError('camera3d unsupported shot override')
    if resource_key(camera['optics']) != resource_key(optics):
        raise ValueError('camera3d optics identity disagrees with selected camera')
    resolved = dict(deepcopy(camera), **_copy(overrides))
    validate(resolved, 'camera')
    if 'optics' in overrides:
        if override_optics is None:
            raise ValueError('camera3d optics override requires its optics document')
        optics = validate(override_optics, 'optics')
        if resource_key(resolved['optics']) != resource_key(optics):
            raise ValueError('camera3d override optics identity differs from its reference')
    elif override_optics is not None:
        raise ValueError('camera3d unexpected override optics without an override reference')
    evaluated = dict(camera=resolved, optics=deepcopy(optics))
    return dict(evaluated, source_identity=dict(id=camera['id'], version=camera['version']),
                evaluation_sha256=hashlib.sha256(canonical_bytes(evaluated)).hexdigest())


def export_document(document, destination):
    """Write one validated document to a new file and return the SHA-256 of the file.

    The folder must exist. An existing file, link or folder is never replaced.
    """
    validate(document)
    return _publish_document(document, destination)


def _publish_document(document, destination):
    """Write already validated data; the complete file appears at once or not at all."""
    data = canonical_bytes(document)
    try:
        target = Path(destination)
        portable_path(target.name)
        target = target.parent.resolve(strict=True) / target.name
        with tempfile.TemporaryDirectory(prefix='.camera3d-document-', dir=target.parent) as directory:
            staged = Path(directory) / 'document.json'
            with staged.open('xb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            _rename_no_replace(staged, target)
    except FileExistsError as exc:
        raise ValueError('camera3d export requires a new path') from exc
    except TypeError as exc:
        raise ValueError('camera3d export requires a file path') from exc
    except (OSError, RuntimeError) as exc:  # RuntimeError: a symlink loop, before Python 3.13
        reason = getattr(exc, 'strerror', None) or type(exc).__name__
        raise ValueError('camera3d cannot export to this folder: ' + reason) from exc
    return hashlib.sha256(data).hexdigest()
