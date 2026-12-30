"""Offline recovery of one exact file from explicitly supplied asset libraries.

This workflow repairs the SQLite blob projection only. It does not recover
canonical records, select versions, or retrieve bytes from a network.
"""
from __future__ import annotations

import hashlib

from asset_library import MAX_VERSIONS
from rig_errors import RigError


def recover_file(destination, reference, logical_path, donors, *, max_versions=64):
    """Repair ``logical_path`` in an exact destination version from local donors.

    ``donors`` is an iterable of already-open AssetLibrary objects explicitly
    chosen by the caller. Each donor is searched in stable reference order and
    only up to ``max_versions`` versions. Candidate bytes are read through the
    donor's verified own-file reader and must match the destination manifest's
    path, byte count, and SHA-256 exactly.

    The returned mapping separates whether the target file was repaired from
    whether the destination's ordinary reader can admit its full dependency
    closure after repair.
    """
    if type(max_versions) is not int or not 1 <= max_versions <= MAX_VERSIONS:
        raise ValueError('max_versions must be a bounded positive integer')
    manifest = destination.inspect(reference, verify_payloads=False)
    target = next((item for item in manifest['files'] if item['path'] == logical_path), None)
    if target is None:
        raise RigError('LIBRARY_REPAIR_MISSING', 'Logical file is not in the pinned destination version.', asset=logical_path)

    # Check this blob alone first: the ordinary reader also checks dependencies.
    try:
        destination.read_own_file_payload(reference, logical_path)
    except RigError:
        target_intact = False
    else:
        target_intact = True

    if target_intact:
        dependency_failures = []
        try:
            destination.read_file(reference, logical_path)
        except RigError as exc:
            dependency_failures.append(dict(
                code=exc.report.get('code', 'DEPENDENCY_FAILED'),
                message='Destination dependency closure remains unavailable.'))
        return dict(status='healthy', repaired=False, path=logical_path,
                    donor=None,
                    donor_versions_scanned=0,
                    search_bound_reached=False,
                    destination_status='ready' if not dependency_failures else 'dependencies-incomplete',
                    dependency_failures=dependency_failures,
                    dependency_error=(dependency_failures[-1]['message'] if dependency_failures else None))

    donor_identity = None
    scanned = 0
    bounded = False
    # Cap both the number of libraries and the total number of version
    # manifests examined. Donor handles are explicitly supplied by the caller.
    donor_iter = iter(donors)
    for donor_index in range(MAX_DONOR_LIBRARIES):
        try:
            donor = next(donor_iter)
        except StopIteration:
            break
        remaining = max_versions - scanned
        if remaining <= 0:
            bounded = True
            break
        refs = donor.list_references(limit=min(remaining + 1, MAX_VERSIONS))
        if len(refs) > remaining:
            bounded = True
            refs = refs[:remaining]
        for donor_ref in refs:
            scanned += 1
            try:
                donor_manifest = donor.inspect(donor_ref, verify_payloads=False)
            except RigError:
                continue
            candidate = next((item for item in donor_manifest['files']
                              if item['path'] == logical_path
                              and item['bytes'] == target['bytes']
                              and item['sha256'] == target['sha256']), None)
            if candidate is None:
                continue
            try:
                payload = donor.read_own_file(donor_ref, logical_path)
            except RigError:
                continue
            if len(payload) != target['bytes'] or hashlib.sha256(payload).hexdigest() != target['sha256']:
                continue
            try:
                destination.recover_blob(target['sha256'], payload, expected_bytes=target['bytes'])
            except RigError as exc:
                return dict(status='unrepaired', repaired=False, path=logical_path,
                            sha256=target['sha256'], bytes=target['bytes'], donor=None,
                            donor_versions_scanned=scanned, search_bound_reached=bounded,
                            destination_status='unrepaired', dependency_failures=[dict(
                                code=exc.report.get('code', 'REPAIR_FAILED'),
                                message='The exact blob could not be repaired by the canonical owner.')])
            donor_identity = dict(donor_ref)
            break
        if donor_identity is not None:
            break
    else:
        try:
            next(donor_iter)
        except StopIteration:
            pass
        else:
            bounded = True

    if donor_identity is None:
        return dict(status='unrepaired', repaired=False, path=logical_path, sha256=target['sha256'],
                    bytes=target['bytes'], donor=None, donor_versions_scanned=scanned,
                    search_bound_reached=bounded,
                    destination_status='unrepaired', dependency_failures=[])

    # Recheck this payload alone; sibling damage is reported by the closure check.
    file_verified = False
    dependency_failures = []
    try:
        payload = destination.read_own_file_payload(reference, logical_path)
        file_verified = len(payload) == target['bytes'] and hashlib.sha256(payload).hexdigest() == target['sha256']
        if not file_verified:
            dependency_failures.append(dict(code='FILE_RECHECK', message='Destination file recheck did not match its pinned identity.'))
    except RigError as exc:
        dependency_failures.append(dict(code=exc.report.get('code', 'READ_FAILED'),
                                        message='Destination own-file verification remains incomplete.'))

    # read_file() is the ordinary user-facing exact reader and verifies the
    # destination's dependency closure. A failure here does not undo or obscure
    # a successful exact file repair.
    closure_verified = False
    try:
        destination.read_file(reference, logical_path)
        closure_verified = True
    except RigError as exc:
        dependency_failures.append(dict(code=exc.report.get('code', 'DEPENDENCY_FAILED'),
                                        message='Destination dependency closure remains unavailable.'))

    return dict(status='repaired' if file_verified else 'unrepaired', repaired=file_verified, path=logical_path, sha256=target['sha256'],
                bytes=target['bytes'], donor=donor_identity,
                donor_versions_scanned=scanned, search_bound_reached=bounded,
                destination_status='ready' if closure_verified else 'file-repaired-dependencies-incomplete',
                file_verified=file_verified, dependency_closure_verified=closure_verified,
                dependency_failures=dependency_failures,
                dependency_error=(dependency_failures[-1]['message'] if dependency_failures else None))


MAX_DONOR_LIBRARIES = 64
