"""Studio QA v1 contracts: a declarative rubric and a hash-chained provenance ledger.

A rubric lists rules and limits; it measures nothing. A ledger links inputs to
outputs; its chain shows changes only against a head hash kept somewhere else.
Importing this module loads only the standard library, never an image, numeric
or 3D package, so 2D checks can share it.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import unicodedata

from rig_contracts import arr, obj, ref
from rig_errors import RigError, finite_json, object_hash, portable_name, require

VERSION = '1.0.0'
RUBRIC, LEDGER = KINDS = ('studio-qa-rubric', 'provenance-ledger')
# What passing a rubric may be reported as; see references/qa-rubric.md.
EVIDENCE_SCOPES = ('fixture_gate', 'production_visual_review')
SEVERITIES = ('error', 'warning')
ORIGIN_LABELS = ('fixture', 'imported', 'generated')
RULE_DOMAINS = {
    'transparent_zero_rgb': '2d', 'cell_margin_bleed': '2d', 'loop_diff_bounds': '2d',
    'core_component_count': '2d', 'chroma_key_residue': '2d', 'foreground_coverage': '2d',
    'luminance_clipping': '2d', 'manifold_watertight': '3d', 'texel_density': '3d',
    'bone_weight_norm': '3d', 'aabb_scale_m': '3d'}
# Shared by every tool that compares a ledger with files on disk.
VERIFICATION_CODES = {
    'SHA_MISMATCH': 'A file does not have its newest recorded SHA-256.',
    'SYMLINK_REJECTED': 'A checked path or a scanned folder contains a symbolic link.',
    'ORPHAN_OUTPUTS': 'A scanned folder contains files that no entry records.'}
LIMITS = dict(entries=1024, reference_assets=1024, artifact_outputs=4096, tool_versions=32,
              file_bytes=1024**3, scanned_items=100_000)
EMPTY_SHA256 = hashlib.sha256(b'').hexdigest()
# Every ledger carries this text, so a copied record cannot claim more than it shows.
ASSURANCE = dict(
    signed=False,
    proves='If the last entry_sha256 equals a copy kept outside this file, the ledger ID and every entry are '
           'unchanged since that copy was made.',
    claims='The brief, seed, origin labels, tool versions and the link from inputs to outputs are statements by '
           'whoever wrote the ledger. It does not show who wrote it, when, or that a tool ran.')
_END = r'(?![\s\S])'


def _nullable(schema):
    return {'anyOf': [schema, {'type': 'null'}]}


@lru_cache(maxsize=1)
def _definitions():
    identifier = dict(type='string', pattern=r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}' + _END)
    # Closed character sets: a name or version has no room for a path, host or account.
    tool_text = dict(type='string', pattern=r'^[A-Za-z0-9][A-Za-z0-9._+-]{0,63}' + _END)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)' + _END)
    digest = dict(type='string', pattern='^[0-9a-f]{64}' + _END)
    # Relative and slash-separated. No component ends in a dot or space, which also excludes "." and "..".
    character = r'[^/\\:<>"|?*\x00-\x1f\x7f\ud800-\udfff'
    component = character + ']*' + character + r' .]'
    path = dict(type='string', minLength=1, maxLength=1024,
                pattern='^(?!~)' + component + '(?:/' + component + ')*' + _END)
    fraction = dict(type='number', minimum=0, maximum=1)
    positive = dict(type='number', exclusiveMinimum=0, maximum=1e9)
    count = dict(type='integer', minimum=0, maximum=2_000_000_000)
    size = arr(positive, 3, 3)
    file = obj(dict(path=path, sha256=digest, bytes=dict(type='integer', minimum=1, maximum=LIMITS['file_bytes'])))

    limits = {
        'transparent_zero_rgb': dict(max_pixels=dict(type='integer', const=0)),
        'cell_margin_bleed': dict(margin_px=dict(type='integer', minimum=1, maximum=2047), max_pixels=count),
        'loop_diff_bounds': dict(max_median_ratio=positive, floor_delta=fraction),
        'core_component_count': dict(core_alpha_threshold=dict(type='integer', minimum=1, maximum=127),
                                     minimum=count, maximum=count),
        'chroma_key_residue': dict(max_distance=dict(type='number', minimum=0, maximum=442), max_pixels=count),
        'foreground_coverage': dict(minimum=fraction, maximum=fraction),
        'luminance_clipping': dict(clip_level=dict(type='number', exclusiveMinimum=0, maximum=1),
                                   max_clipped_pct=dict(type='number', minimum=0, exclusiveMaximum=100)),
        'manifold_watertight': dict(max_boundary_edges=count, max_nonmanifold_edges=count,
                                    max_inconsistent_winding_edges=count),
        'texel_density': dict(minimum_px_per_m=positive, maximum_px_per_m=positive),
        'bone_weight_norm': dict(max_sum_error=fraction),
        'aabb_scale_m': dict(minimum=size, maximum=size)}
    rule = obj(dict(id={'enum': list(limits)}, severity={'enum': list(SEVERITIES)}, limits={'type': 'object'}))
    rule['allOf'] = [{'if': {'properties': {'id': {'const': name}}, 'required': ['id']},
                      'then': {'properties': {'limits': obj(fields)}}} for name, fields in limits.items()]

    def document(kind, fields):
        fields = dict(schema_version=dict(type='integer', const=1), kind={'const': kind},
                      id=identifier, version=version, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)),
                   list(fields))

    rubric = document(RUBRIC, dict(evidence_scope={'enum': list(EVIDENCE_SCOPES)},
                                   rules=arr(rule, 1, len(limits))))
    entry = obj(dict(
        sequence=dict(type='integer', minimum=0, maximum=LIMITS['entries'] - 1),
        previous_sha256=_nullable(digest), brief_text_sha256=_nullable(digest),
        seed=_nullable(dict(type='integer', minimum=0, maximum=2**32 - 1)),
        reference_assets=arr(obj(dict(path=path, sha256=digest, origin_label={'enum': list(ORIGIN_LABELS)})),
                             0, LIMITS['reference_assets']),
        tool_versions=arr(obj(dict(name=tool_text, version=_nullable(tool_text))), 1, LIMITS['tool_versions']),
        artifact_outputs=arr(obj(dict(path=path, sha256=digest)), 1, LIMITS['artifact_outputs']),
        entry_sha256=digest))
    ledger = document(LEDGER, dict(assurance={'const': ASSURANCE}, entries=arr(entry, 1, LIMITS['entries'])))
    return dict(file=file, limits=limits, documents={RUBRIC: rubric, LEDGER: ledger})


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    definitions = deepcopy(_definitions())
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch ' + kind + ' v1',
        'description': 'Structural validation only; runtime also checks rule limits, the hash chain and paths.',
        '$defs': {'file': deepcopy(definitions['file'])}, **document}
        for kind, document in definitions['documents'].items()}


def rule_catalog():
    """Every rule ID with its domain and the limits a rubric must state for it."""
    return {name: dict(domain=RULE_DOMAINS[name], limits=list(fields))
            for name, fields in _definitions()['limits'].items()}


def brief_text_sha256(text):
    """Hash a brief the one way every writer and checker must: NFC, LF line ends, UTF-8."""
    text = unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n'))
    require(bool(text.strip()), 'STUDIO_QA_EMPTY_HASH', 'The brief is empty; record null instead.', stage='studio-qa')
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def entry_sha256(ledger_id, entry):
    """Hash one ledger entry, bound to its ledger and to the entry before it."""
    return object_hash(dict(kind=LEDGER, schema_version=1, id=ledger_id,
                            entry={key: value for key, value in entry.items() if key != 'entry_sha256'}))


def recorded_files(value):
    """Return {path: SHA-256} with the newest record of every path a valid document names."""
    files = {}
    for entry in value.get('entries', []):
        files.update((item['path'], item['sha256']) for item in entry['reference_assets'] + entry['artifact_outputs'])
    for extension in value.get('extensions', []):
        path, digest = extension['payload']['path'], extension['payload']['sha256']
        require(files.setdefault(path, digest) == digest, 'STUDIO_QA_HASH_CONFLICT',
                'An extension payload has another hash than the newest record of its path.', asset=path,
                stage='studio-qa')
    return files


def _rubric(value):
    seen = set()
    for index, rule in enumerate(value['rules']):
        name, limits = rule['id'], rule['limits']
        require(name not in seen, 'STUDIO_QA_RULE', 'List each rule once.', asset=name, stage='studio-qa')
        seen.add(name)
        for lower in limits:
            if lower.startswith('minimum'):
                low, high = limits[lower], limits[lower.replace('minimum', 'maximum')]
                pairs = zip(low, high) if isinstance(low, list) else [(low, high)]
                require(all(a <= b for a, b in pairs), 'STUDIO_QA_LIMITS', 'A minimum is above its maximum.',
                        asset=f'/rules/{index}/limits/{lower}', stage='studio-qa')


def _ledger(value):
    previous, origins, aliases = None, {}, {}
    for index, entry in enumerate(value['entries']):
        where = f'/entries/{index}'

        def check(condition, code, message, asset=where, **details):
            require(condition, code, message, asset=asset, stage='studio-qa', **details)

        check(entry['sequence'] == index and entry['previous_sha256'] == previous, 'STUDIO_QA_CHAIN',
              'Entry does not follow the entry before it.', expected=dict(sequence=index, previous_sha256=previous),
              observed={key: entry[key] for key in ('sequence', 'previous_sha256')})
        actual = entry_sha256(value['id'], entry)
        check(entry['entry_sha256'] == actual, 'STUDIO_QA_CHAIN', 'Entry content does not match its entry_sha256.',
              expected=entry['entry_sha256'], observed=actual)
        previous = actual
        references, outputs = entry['reference_assets'], entry['artifact_outputs']
        check(references or entry['brief_text_sha256'] is not None or entry['seed'] is not None, 'STUDIO_QA_INPUT',
              'Record at least one input: a brief, a seed or a reference asset.')
        check(entry['brief_text_sha256'] != EMPTY_SHA256, 'STUDIO_QA_EMPTY_HASH',
              'This is the hash of empty input; record null when there was no brief.', where + '/brief_text_sha256')
        tools = [tool['name'].casefold() for tool in entry['tool_versions']]
        check(len(tools) == len(set(tools)), 'STUDIO_QA_TOOL', 'List each tool once.')
        paths = [item['path'] for item in references + outputs]
        check(len(paths) == len(set(paths)), 'STUDIO_QA_PATH',
              'Each reference and output of an entry needs its own path.')
        for item in references + outputs:
            check(item['sha256'] != EMPTY_SHA256, 'STUDIO_QA_EMPTY_HASH', 'This is the hash of an empty file.',
                  item['path'])
            _portable(item['path'], aliases)
        for item in references:
            label = origins.setdefault(item['sha256'], item['origin_label'])
            check(label == item['origin_label'], 'STUDIO_QA_ORIGIN',
                  'The same content already has another origin label.', item['path'], expected=label,
                  observed=item['origin_label'])


def _portable(path, aliases):
    portable_name(path)
    alias = unicodedata.normalize('NFC', path).casefold()
    require(path == unicodedata.normalize('NFC', path) and aliases.setdefault(alias, path) == path,
            'STUDIO_QA_PATH', 'Paths must use Unicode NFC and must not case-collide.', asset=path, stage='studio-qa')


def _schema_error(value, schema):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('STUDIO_QA_DEPENDENCY', 'Install jsonschema from requirements-delivery.txt or '
                       'requirements-rig.txt for contract validation.', stage='studio-qa') from exc
    # JSON Schema calls 8.0 an integer, but 8.0 and 8 have different entry hashes.
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    return next(validators.extend(Draft202012Validator, type_checker=strict)(schema).iter_errors(value), None)


def validate_contract(value):
    """Validate strict shape, rule limits and the hash chain; never read a recorded file."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'STUDIO_QA_KIND', 'Expected a versioned studio QA document.',
            stage='studio-qa', expected=list(KINDS))
    error = _schema_error(value, schemas()[kind + '.schema.json'])
    if error:
        # Most messages repeat the rejected value, which may be the local path that made it invalid.
        # These two name only a field.
        named = error.validator in ('required', 'additionalProperties')
        raise RigError('STUDIO_QA_SCHEMA', error.message[:2048] if named else 'This value is not valid here.',
                       stage='studio-qa', asset='/' + '/'.join(map(str, error.absolute_path)),
                       expected=None if named else {error.validator: error.validator_value})
    (_rubric if kind == RUBRIC else _ledger)(value)
    aliases = {}
    for path in recorded_files(value):
        _portable(path, aliases)
    return value
