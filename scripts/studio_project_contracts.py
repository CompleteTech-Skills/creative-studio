"""Standalone studio-project v1 declarations and in-memory graph validation.

Validation does not read paths, calculate closure hashes, or execute targets.
The returned order is a list of target IDs, with lexical tie-breaking among
currently ready targets. The supplied project and its records are untouched.
"""
from heapq import heappop, heappush
import unicodedata

from portable_paths import existing_relative

STAGES = ('opencad', 'geonodes', 'rig', 'lookdev', 'scene3d', 'bridge_2d3d',
          'production2d', 'export_bundle')
MAX_TARGETS = 4096
MAX_PATHS = 4096
MAX_MEMORY_BYTES = 2 * 1024**3
MAX_SECONDS = 86400
_END = r'(?![\s\S])'
_ID = dict(type='string', pattern=r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}' + _END)
_PATH = dict(type='string', minLength=1, maxLength=1024,
             pattern=r'^(?!/)(?!.*(?:^|/)\.{1,2}(?:/|$))(?!.*//)[^\\:<>"|?*\x00-\x1f]+(?<!/)' + _END)
# Characters mapped to zero by HFS+ FastUnicodeCompare (TN1150).
_HFS_IGNORABLE = frozenset(map(chr, (*range(0x200c, 0x2010), *range(0x202a, 0x202f),
                                     *range(0x206a, 0x2070), 0xfeff)))


def _object(properties):
    return dict(type='object', properties=properties, required=list(properties),
                additionalProperties=False)


def _array(items, maximum, minimum=0):
    return dict(type='array', items=items, minItems=minimum, maxItems=maximum,
                uniqueItems=True)


def schemas():
    """Return the draft 2020-12 schema without importing validation backends."""
    resources = _object(dict(max_memory_bytes=dict(type='integer', minimum=1, maximum=MAX_MEMORY_BYTES),
                             max_seconds=dict(type='integer', minimum=1, maximum=MAX_SECONDS)))
    target = _object(dict(id=_ID, stage=dict(enum=list(STAGES)),
                          depends_on=_array(_ID, MAX_TARGETS),
                          inputs=_array(_PATH, MAX_PATHS),
                          outputs=_array(_PATH, MAX_PATHS, minimum=1), resources=resources))
    schema = _object(dict(schema_version=dict(type='integer', const=1),
                          kind=dict(const='studio-project'), project_id=_ID,
                          targets=_array(target, MAX_TARGETS, minimum=1)))
    schema.update({'$schema': 'https://json-schema.org/draft/2020-12/schema',
                   '$id': 'studio-project.schema.json', 'title': 'Studio project v1'})
    return {'studio-project.schema.json': schema}


def _hfs_units(component):
    # TN1150 uses Unicode 3.2 decomposition with these BMP exclusions.
    # Reordering combining marks cannot change the number of UTF-16 units.
    units = 0
    for char in component:
        if ord(char) > 0xffff:
            units += 2
        elif '\u2000' <= char <= '\u2fff' or '\uf900' <= char <= '\ufaff':
            units += 1
        else:
            units += len(unicodedata.ucd_3_2_0.normalize('NFD', char))
    return units


def _canonical_fold(path):
    return unicodedata.normalize('NFD', unicodedata.normalize('NFD', path).casefold())


def _check_output_ownership(keys):
    seen = set()
    for path in sorted(keys):
        parts = path.split('/')
        if path in seen or any('/'.join(parts[:index]) in seen for index in range(1, len(parts))):
            raise ValueError('STUDIO_PROJECT_GRAPH: conflicting output ownership: ' + path)
        seen.add(path)


def validate_project(project):
    """Validate structure and graph, returning a deterministic dependency order.

    Output ownership is exclusive, including case-insensitive aliases and
    ancestor/descendant paths, to be portable across supported filesystems.
    """
    from jsonschema import Draft202012Validator

    error = next(Draft202012Validator(schemas()['studio-project.schema.json']).iter_errors(project), None)
    if error is not None:
        raise ValueError('STUDIO_PROJECT_SCHEMA: ' + error.message)
    targets = project['targets']
    by_id = {}
    outputs = []
    for target in targets:
        identifier = target['id']
        if any(type(value) is not int for value in target['resources'].values()):
            raise ValueError('STUDIO_PROJECT_SCHEMA: resource limits must be integers')
        if identifier in by_id:
            raise ValueError('STUDIO_PROJECT_GRAPH: duplicate target ID: ' + identifier)
        by_id[identifier] = target
        for field in ('inputs', 'outputs'):
            for path in target[field]:
                existing_relative(path, profile='scene3d')
                # macOS PATH_MAX includes the terminating null byte.
                if len(path.encode('utf-8')) > 1023:
                    raise ValueError('STUDIO_PROJECT_SCHEMA: relative path exceeds 1023 UTF-8 bytes')
                for part in path.split('/'):
                    if not _HFS_IGNORABLE.isdisjoint(part):
                        raise ValueError('STUDIO_PROJECT_SCHEMA: HFS+ ignorable character in path')
                    if len(part.encode('utf-8')) > 255:
                        raise ValueError('STUDIO_PROJECT_SCHEMA: path component exceeds 255 UTF-8 bytes')
                    if _hfs_units(part) > 255:
                        raise ValueError('STUDIO_PROJECT_SCHEMA: path component exceeds 255 UTF-16 units on HFS+')
                if field == 'outputs':
                    outputs.append(path)
    # Decomposition can move marks across an iota subscript before it folds
    # to a letter, so canonical folding can both gain and lose direct matches.
    _check_output_ownership(path.casefold() for path in outputs)
    _check_output_ownership(_canonical_fold(path) for path in outputs)

    indegree = {identifier: 0 for identifier in by_id}
    successors = {identifier: [] for identifier in by_id}
    for identifier, target in by_id.items():
        for prerequisite in target['depends_on']:
            if prerequisite not in by_id:
                raise ValueError('STUDIO_PROJECT_GRAPH: missing prerequisite: ' + prerequisite)
            indegree[identifier] += 1
            successors[prerequisite].append(identifier)
    ready = []
    for identifier, degree in indegree.items():
        if not degree:
            heappush(ready, identifier)
    order = []
    while ready:
        identifier = heappop(ready)
        order.append(identifier)
        for successor in successors[identifier]:
            indegree[successor] -= 1
            if not indegree[successor]:
                heappush(ready, successor)
    if len(order) != len(by_id):
        raise ValueError('STUDIO_PROJECT_GRAPH: cyclic dependencies')
    return order
