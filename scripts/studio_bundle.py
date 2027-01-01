"""Package selected, already built studio-project targets as a reproducible ZIP."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from atomic_publish import _rename_no_replace
import reproducible_archive
from rig_errors import open_payload, portable_name
from studio_project_contracts import validate_project
import studio_provenance_ledger as ledger

_MANIFEST = 'bundle-manifest.json'
_MANIFEST_KEYS = frozenset(reproducible_archive._name_keys(_MANIFEST))

_RESERVED_TRANSFORM_KEYS = frozenset({
    'fixture', 'fixture_mode', 'hatchfixture', 'review', 'review_status', 'approved',
})

# Producers use these fields for both approvals and disclaimers.
_REVIEW_FIELDS = frozenset({
    'production_approved', 'visual_approved', 'production_artwork_approved',
    'approved_artwork', 'visual_approval', 'production_visual_approval',
    'artistic_approval', 'semantic_approval', 'review_approval', 'grants_approval',
    'new_approval_recorded', 'production_approval', 'production_art_approval',
    'artwork_approval', 'human_approval', 'licensing_approval',
    'production_or_human_approval', 'review_or_production_approval',
    'accepted', 'production_acceptance', 'production_art_acceptance',
    'production_artwork_accepted', 'new_production_artwork_accepted',
    'reviewed', 'base_reviewed', 'base_review', 'independent_review',
    'artistic_review', 'semantic_review', 'semantic_status', 'content_review',
    'production_review', 'production_visual_review', 'caption_review_performed',
    'new_visual_review_performed',
    'human_review', 'visual_review', 'visually_reviewed', 'visual_review_performed',
    'review_state', 'approval_status', 'approval',
})


def _check_reserved(name):
    first = name.split('/', 1)[0]
    if not _MANIFEST_KEYS.isdisjoint(reproducible_archive._name_keys(first)):
        raise ValueError(f'reserved bundle path: {name}')


def _select(project, include, receipts):
    order = validate_project(project)
    by_id = {target['id']: target for target in project['targets']}
    if include is not None:
        if (not isinstance(include, (list, tuple)) or not include
                or any(not isinstance(key, str) or key not in by_id for key in include)
                or len(set(include)) != len(include)):
            raise ValueError('include must list distinct, known target IDs')
        selected = set(include)
        order = [key for key in order if key in selected]
    if not isinstance(receipts, dict) or receipts.keys() - by_id.keys():
        raise ValueError('receipts must map known target IDs to local ledger paths')
    for key in order:
        if key not in receipts:
            raise ValueError(f'unbuilt target {key}: missing provenance receipt')
        portable_name(receipts[key], profile='scene3d')
    return [by_id[key] for key in order]


def _inventory(root, targets, receipts):
    names = [name for target in targets for name in target['outputs']]
    names.extend(receipts[target['id']] for target in targets)
    for name in names:
        _check_reserved(name)
    # Apply the packer's alias, link and size rules to the originals, before
    # copying could conceal links or merge names on a case-insensitive volume.
    try:
        entries = reproducible_archive._inventory(
            root, names, reproducible_archive.DEFAULT_MAX_MEMBERS - 1,
            reproducible_archive.DEFAULT_MAX_BYTES)
    except OSError as exc:
        path = Path(exc.filename).relative_to(root).as_posix() if exc.filename else 'unknown path'
        raise ValueError(f'missing or unreadable output or receipt: {path}') from exc
    return {name: info.st_size for name, _, info in entries}


def _snapshot(root, stage, name, size):
    """Hash the very stream copied, bounding reads by the admitted file size."""
    path = stage / name
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with open_payload(root, name) as (source, info), path.open('xb') as dest:
        if info.st_size != size or info.st_nlink != 1:
            raise ValueError(f'changed or linked file: {name}')
        remaining = size
        while remaining:
            block = source.read(min(remaining, 1024 * 1024))
            if not block:
                raise ValueError(f'truncated file: {name}')
            dest.write(block)
            digest.update(block)
            remaining -= len(block)
        if source.read(1):
            raise ValueError(f'file grew: {name}')
    return dict(path=name, size=size, sha256=digest.hexdigest(), review_status='unreviewed')


def _claims_review(key, value):
    if key in ('status', 'verdict'):
        return isinstance(value, str) and value.strip().casefold() in ('approved', 'reviewed')
    if key not in _REVIEW_FIELDS:
        return False
    # State catalogs use semantic_review for a checklist of instructions.
    if key == 'semantic_review' and isinstance(value, list):
        return any(_claims_review(key, item) for item in value)
    if isinstance(value, str):
        value = value.strip().casefold()
        if key == 'visual_review' and value in ('recorded-production-review', 'current-fixture-gate'):
            return True
        return value in ('approved', 'reviewed', 'accepted', 'true', '1')
    return bool(value)


def _check_metadata(value):
    """Transform parameters have no authority to supply evidence labels."""
    if isinstance(value, dict):
        for key, child in value.items():
            key = key.casefold()
            if key in _RESERVED_TRANSFORM_KEYS or _claims_review(key, child):
                raise ValueError('unverified fixture or review claim in transforms')
            _check_metadata(child)
    elif isinstance(value, list):
        for child in value:
            _check_metadata(child)


def _evidence(root, receipt, target, references):
    result = ledger.verify(receipt, root)
    identifier = target['id']
    if result['status'] != 'VALID':
        raise ValueError(f"target {identifier}: {result['status']} in {receipt.name}")

    evidence = {}
    for entry in ledger.history(receipt):
        if entry['review'] is not None:
            raise ValueError(f'target {identifier}: unverified review metadata')
        _check_metadata(entry['transforms'])
        fixture = False
        for ref in entry['references']:
            name, origin = ref['path'], ref['origin']
            portable_name(name, profile='scene3d')
            _check_reserved(name)
            previous = references.setdefault(name, ref)
            if previous['origin'] != origin:
                raise ValueError(f'conflicting fixture or origin labels for {name}')
            if previous['sha256'] != ref['sha256']:
                raise ValueError(f'conflicting reference hashes for {name}')
            fixture |= origin == 'fixture'
        for output in entry['outputs']:
            name = output['path']
            if name in evidence:
                raise ValueError(f'target {identifier}: ambiguous evidence for {name}')
            evidence[name] = (output['sha256'], fixture)

    expected = set(target['outputs'])
    if expected != evidence.keys():
        paths = ', '.join(sorted(expected ^ evidence.keys()))
        raise ValueError(f'target {identifier}: receipt and declared outputs differ: {paths}')
    return evidence


def export_bundle(project, project_root, destination, *, receipts, include=None):
    """Publish a new ZIP and return its manifest.

    Supply a studio-project v1 dict and a mapping from target IDs to relative
    JSONL ledger names. Each selected ledger must cover exactly that target's
    outputs, once each. By default select every target. An explicit list of
    IDs selects only those targets, in the project validator's graph order.
    """
    targets = _select(project, include, receipts)
    root, destination = Path(project_root), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('bundle destination already exists')
    sizes = _inventory(root, targets, receipts)
    with tempfile.TemporaryDirectory(prefix='.studio-bundle-', dir=destination.parent) as tmp:
        stage = Path(tmp) / 'payload'
        members = []
        references = {}
        for target in targets:
            key = target['id']
            receipt = receipts[key]
            if sizes[receipt] > ledger.MAX_LEDGER:
                raise ValueError(f'target {key}: oversized ledger')
            # Verify and interpret the same private copy that will be shipped.
            record = _snapshot(root, stage, receipt, sizes[receipt])
            evidence = _evidence(root, stage / receipt, target, references)
            members.append(dict(record, kind='receipt', target=key,
                                fixture=any(fixture for _, fixture in evidence.values())))
            for name in sorted(evidence):
                expected, fixture = evidence[name]
                artifact = _snapshot(root, stage, name, sizes[name])
                if artifact['sha256'] != expected:
                    raise ValueError(f'target {key}: changed output {name}')
                members.append(dict(artifact, kind='artifact', target=key,
                                    receipt=receipt, fixture=fixture))

        # A reference can name an output or receipt staged before or after
        # its ledger was verified against the live project.
        for member in members:
            name = member['path']
            if name in references and references[name]['sha256'] != member['sha256']:
                raise ValueError(f'conflicting reference and member hashes for {name}')

        # Local-only references also share the members' portable namespace.
        files = sizes.keys() | references.keys()
        reproducible_archive._inventory(root, sorted(files), len(files), sys.maxsize)
        members.sort(key=lambda member: member['path'])
        manifest = dict(schema_version=1, project_id=project['project_id'],
                        targets=[target['id'] for target in targets], members=members)
        data = json.dumps(manifest, sort_keys=True, separators=(',', ':'), allow_nan=False)
        (stage / _MANIFEST).write_bytes((data + '\n').encode('ascii'))
        archive = Path(tmp) / 'bundle.zip'
        reproducible_archive.pack(stage, [*sizes, _MANIFEST], archive, 'zip')
        _rename_no_replace(archive, destination)
    return manifest
