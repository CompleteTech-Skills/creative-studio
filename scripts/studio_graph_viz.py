"""Draw the dependency graph of Studio manifests as Mermaid or Graphviz DOT text.

Reads Model3D, Scene3D, Director, OpenCAD, asset-library and look-development
records, checks each with its owner's validator and compares the files they pin
with the bytes on disk. It writes text only and never starts Graphviz. A
matching hash shows that bytes are unchanged, not that anyone approved them.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import posixpath
import re
import sys
import unicodedata

import asset_library_contracts
import director_contracts
import director_graph
import lookdev_contracts
import model3d_contracts
from rig_errors import MAX_JSON_BYTES, RigError, decode_json, open_payload, require
import scene3d_contracts

LIMITS = dict(files=4096, total_bytes=1024**3, nodes=8192, edges=32768)
HASH_PREFIX = 12
# Worst first; a node shows the first status that applies. Fill, border.
STATUSES = {
    'missing': ('#f5b7b1', '#922b21'),     # no regular file at the recorded path
    'invalid': ('#d7bde2', '#6c3483'),     # unreadable, or a manifest its contract rejects
    'stale': ('#fad7a0', '#af601a'),       # a record pins other bytes than the file holds
    'affected': ('#f9e79f', '#9a7d0a'),    # depends on something listed above
    'unchecked': ('#e5e7e9', '#566573'),   # nothing on disk was compared
    'step': ('#d6eaf8', '#21618c'),        # planned Director operation, not a file
    'verified': ('#d5f5e3', '#1e8449'),    # bytes match every hash recorded for them
}
# Fields that hold what a record produced; every other file it names is an input.
OUTPUTS = {'opencad-build': ('artifacts',), 'model3d-job': ('outputs',), 'model3d-export': ('files',),
           'model3d-provider-receipt': ('outputs',), 'model3d-processing-stage': ('outputs',),
           'model3d-repair-operation': ('after',), 'model3d-archive': ('archive',)}


def _family(kind):
    """Name the owner of a manifest kind, or None for any other JSON."""
    if not isinstance(kind, str):
        return None
    if kind == 'asset-library-version':
        return 'asset-library'
    # Both project schema versions use director-project. Other Director tools also write reports.
    if kind in ('execution-plan', 'director-creative-brief', 'director-story-plan', 'director-shot-plan',
                'director-asset-spec', 'director-character-identity', 'director-project',
                'director-request', 'director-result'):
        return 'director'
    if kind in ('opencad-spec', 'opencad-build', 'opencad-inspection', 'opencad-tolerance-report'):
        return 'opencad'
    return ('model3d' if kind in model3d_contracts.KINDS.values() else
            'scene3d' if kind in scene3d_contracts.MANIFEST_KINDS else
            'lookdev' if kind in lookdev_contracts.KINDS else None)


def _manifest_limit(family):
    """Return the owner's source byte limit and error code for a manifest family."""
    return {
        'asset-library': (asset_library_contracts.MAX_MANIFEST_BYTES, 'LIBRARY_LIMIT'),
        'director': (director_contracts.MAX_BYTES, 'DIRECTOR_LIMIT'),
        'lookdev': (lookdev_contracts.MAX_RESOURCE_BYTES, 'LOOKDEV_LIMIT'),
        'scene3d': (scene3d_contracts.MAX_DOCUMENT_BYTES, 'SCENE3D_CONTRACT'),
    }.get(family)


def _decode_manifest(payload):
    """Decode JSON normally; check the owner's byte limit and Scene3D rounding."""
    value = decode_json(payload)
    family = _family(value.get('kind')) if isinstance(value, dict) else None
    limit = _manifest_limit(family)
    if limit is not None:
        max_bytes, code = limit
        require(len(payload) <= max_bytes, code, f'Manifest exceeds the {max_bytes}-byte bound.',
                stage='studio-graph')
    if family == 'scene3d':
        value = decode_json(payload, mark_rounded_integers=True)
    return value, family


def _opencad():
    """The OpenCAD contracts are a separate addition; a checkout may lack them."""
    try:
        import opencad_contracts
    except ModuleNotFoundError as exc:
        if exc.name != 'opencad_contracts':
            raise
        return None
    return opencad_contracts


def _artifacts(value):
    """Yield the outermost Director references; each one nests its own evidence."""
    if isinstance(value, dict):
        if value.keys() == director_contracts.ARTIFACT_KEYS:
            yield value
        else:
            for child in value.values():
                yield from _artifacts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _artifacts(child)


@contextmanager
def _path_errors():
    """Path.resolve raises RuntimeError for symlink loops before Python 3.13."""
    try:
        yield
    except RuntimeError as exc:
        raise RigError('RIG_PATH', 'Cannot resolve the input path.', stage='studio-graph') from exc


class _Graph:
    """File, step, library version and look snapshot nodes use separate keys.

    An edge runs from a dependency to its user and keeps the hashes the record
    states, as (node, sha256, target_revision). The node is the target
    for a file the record made. Outputs and nested Director evidence apply
    only to the recorded revision of the target.
    """

    def __init__(self, root, check_files):
        self.root, self.check_files = root, check_files
        self.nodes, self.edges, self.incoming = {}, {}, {}
        self.pending, self.locks, self.library = [], deque(), {}
        self.files = self.read_bytes = 0

    def limit(self, name, observed, **details):
        require(observed <= LIMITS[name], 'STUDIO_GRAPH_LIMIT', 'The graph exceeds its limit: ' + name,
                stage='studio-graph', expected=LIMITS[name], **details)

    def node(self, key, **fields):
        if key not in self.nodes:
            if key[0] == 'file':
                self.files += 1
                self.limit('files', self.files)
            self.nodes[key] = dict(title=None, kind=None, sha256=None, status=None)
            self.limit('nodes', len(self.nodes))
        self.nodes[key].update(fields)
        return key

    def edge(self, source, target, *pins):
        self.edges.setdefault((source, target), set()).update(pins)
        self.incoming.setdefault(target, set()).add(source)
        self.limit('edges', len(self.edges))

    def file(self, record, base='', profile='default'):
        key = ('file', posixpath.join(base, record['path']))
        if key not in self.nodes:
            self.pending.append((self.node(key), profile))
        return key

    def uses(self, user, record, base='', *, profile='default', revision=None):
        source = self.file(record, base, profile)
        self.edge(source, user, (source, record['sha256'], revision))
        return source

    def makes(self, maker, record):
        target = self.file(record)
        self.edge(maker, target, (target, record['sha256'], record['sha256']))

    def artifact(self, user, record, revision=None):
        source = self.uses(user, record, revision=revision)
        for child in [*record['dependencies'], record['provenance_ref']]:
            if child is not None:
                self.artifact(source, child, record['sha256'])

    def read(self, path, profile='default'):
        """Hash one file inside the root; keep the bytes of JSON documents."""
        digest, size = hashlib.sha256(), 0
        kept = [] if path.casefold().endswith('.json') else None
        with _path_errors(), open_payload(self.root, path, profile=profile) as (stream, _):
            while chunk := stream.read(1024 * 1024):
                size += len(chunk)
                self.read_bytes += len(chunk)
                self.limit('total_bytes', self.read_bytes, asset=path, correction='Use --no-check.')
                digest.update(chunk)
                if kept is not None:
                    kept.append(chunk)
                    if size > MAX_JSON_BYTES:
                        kept = None
        return digest.hexdigest(), None if kept is None else b''.join(kept)

    def expand(self, key, value):
        """Validate one manifest with its owner's contract, then add what it names."""
        family, kind = _family(value['kind']), value['kind']
        if family == 'director':
            self.director(key, value)
        elif family == 'asset-library':
            self.library_version(key, value)
        elif family == 'scene3d':
            value = scene3d_contracts.validate_document(value)
            # A lock repeats references that other records make, so it only fills gaps later.
            self.locks.extend((key, item) for item in value.pop('dependency_lock', []))
            for item in scene3d_contracts.all_refs(value):
                self.uses(key, item, profile='scene3d')
        elif family == 'lookdev':
            lookdev_contracts.validate_resource(value)
            for item in value['dependencies'] + ([value['file']] if kind == 'texture3d' else []):
                self.uses(key, item)
            if kind == 'look3d':
                for field in ('identity', 'style'):
                    pin = value[field]
                    snapshot = self.node(('snapshot', field, pin['id'], pin['version'], pin['sha256']),
                                         title=pin['id'] + ' ' + pin['version'], kind=field + ' snapshot',
                                         sha256=pin['sha256'], status='unchecked')
                    self.edge(snapshot, key)
        else:
            owner = model3d_contracts if family == 'model3d' else _opencad()
            owner.validate_contract(value)
            if kind == 'opencad-build':
                inputs = ([value['spec']] if value['spec'] is not None else []) + [value['source']['file']] + value['dependencies']
                outputs = [artifact['file'] for artifact in value['artifacts']]
            else:
                made = OUTPUTS.get(kind, ())
                inputs = _files({name: child for name, child in value.items() if name not in made})
                outputs = _files([value[name] for name in made])
            for item in inputs:
                self.uses(key, item)
            for item in outputs:
                self.makes(key, item)
        # A library version keeps its id in its identity; Director requests and results have only a method.
        name = value.get('id') or value.get('identity', {}).get('id') or value.get('method')
        version = value.get('version') or value.get('semantic_version')
        self.node(key, title=' '.join(filter(None, (name, version))), kind=kind)

    def library_version(self, key, value):
        asset_library_contracts.validate(value)
        identity = ('library', value['identity']['id'], value['version'])
        first, _ = self.library.get(identity, (key, None))
        require(self.nodes[first]['sha256'] == self.nodes[key]['sha256'], 'STUDIO_GRAPH_DUPLICATE',
                'Two different manifests describe one asset version.',
                asset=key[1], stage='studio-graph')
        self.library.setdefault(identity, (key, value['manifest_sha256']))
        for item in value['files']:  # Payload paths are relative to the manifest.
            self.uses(key, item, posixpath.dirname(key[1]))
        references = [entry['target'] for entry in value['dependencies']]
        references.extend(value['provenance']['parents'])
        references.extend(value['metadata']['style_refs'])
        for item in references:
            source = self.node(('library', item['id'], item['version']), title=item['id'] + ' ' + item['version'],
                               kind='asset-library-version', status='unchecked')
            self.edge(source, key, (source, item['sha256'], None))

    def director(self, key, value):
        if value['kind'] == 'execution-plan':
            director_graph.validate_plan(value)
            graph, rest = value, {name: child for name, child in value.items() if name not in ('nodes', 'edges')}
        else:
            director_contracts.validate_document(value)
            graph, rest = None, value
            if value['kind'] == 'director-result' and value['method'] == 'GraphCompiler.compile':
                graph, rest = value['value'], dict(value, value=None)
        for item in _artifacts(rest):
            self.artifact(key, item)
        if graph is None:
            return
        for step in graph['nodes']:
            # Both contracts admit planned steps only, so no step names an output yet.
            target = self.node(('step', key[1], step['id']), title=step['id'], kind=step['operation'], status='step')
            for item in _artifacts(step):
                self.artifact(target, item)
        for edge in graph['edges']:
            self.edge(('step', key[1], edge['source']), ('step', key[1], edge['target']))
        for name in {step['id'] for step in graph['nodes']} - {edge['target'] for edge in graph['edges']}:
            self.edge(key, ('step', key[1], name))

    def supplied(self, path):
        """Read a manifest the caller named; any problem with it is an error."""
        key = self.node(('file', path))
        digest, payload = self.read(path)
        require(payload is not None, 'STUDIO_GRAPH_INPUT', 'Manifests must be .json files of at most 32 MiB.',
                asset=path, stage='studio-graph')
        value, family = _decode_manifest(payload)
        require(family is not None, 'STUDIO_GRAPH_KIND', 'Expected a Model3D, Scene3D, Director, OpenCAD, '
                'asset-library or look-development manifest.', asset=path, stage='studio-graph')
        require(family != 'opencad' or _opencad() is not None, 'STUDIO_GRAPH_KIND',
                'This checkout has no OpenCAD contracts.', asset=path, stage='studio-graph')
        self.node(key, sha256=digest, status='verified')
        self.expand(key, value)

    def follow(self, key, profile):
        """Check a referenced file, and expand it when it is a manifest itself."""
        node = self.nodes[key]
        if node['status'] is not None:
            return
        if not self.check_files:
            node['status'] = 'unchecked'
            return
        try:
            node['sha256'], payload = self.read(key[1], profile)
            node['status'] = 'verified'
            value, family = (None, None) if payload is None else _decode_manifest(payload)
            if family is not None and (family != 'opencad' or
                                       (value['kind'] == 'opencad-build' and _opencad() is not None)):
                self.expand(key, value)
        except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
            code = exc.report['code'] if isinstance(exc, RigError) else ''
            if code.startswith('STUDIO_GRAPH_'):
                raise
            node['status'] = 'missing' if code == 'RIG_MISSING_ASSET' else 'invalid'

    def drain(self):
        while self.pending:
            self.follow(*self.pending.pop())

    def already_depends_on(self, user, file, digest):
        """Find an exact input pin anywhere upstream of this project."""
        if file not in self.nodes:
            return False
        pending, seen = [user], set()
        while pending:
            target = pending.pop()
            if target in seen:
                continue
            seen.add(target)
            revision = self.nodes[target]['sha256']
            for source in self.incoming.get(target, ()):
                pins = self.edges[source, target]
                # Historical evidence cannot report a stale lock to this project.
                if source == file and file != target and (
                        (file, digest, None) in pins or (file, digest, revision) in pins):
                    return True
                if not pins or any(parent in (None, revision) for _, _, parent in pins):
                    pending.append(source)
        return False

    def finish(self):
        """Follow every reference, then settle statuses; return the edges whose hash differs."""
        self.drain()
        while self.locks:
            user, item = self.locks.popleft()
            if not self.already_depends_on(user, ('file', item['path']), item['sha256']):
                self.uses(user, item, profile='scene3d')
                self.drain()
        # Draw an exact library reference from the manifest that was read for it.
        for (source, target), pins in list(self.edges.items()):
            if source in self.library:
                del self.edges[source, target]
                self.incoming[target].remove(source)
                self.edge(self.library[source][0], target, *pins)
        stale, recorded = set(), {}
        users, reached = {}, []
        for edge, pins in self.edges.items():
            source, target = edge
            active = not pins
            for key, digest, revision in pins:
                # Keep historical evidence visible. Its consumer already has a
                # stale input, so only current evidence can affect other users.
                applies = revision is None or revision == self.nodes[target]['sha256']
                active |= applies
                owner, actual = self.library.get(key) or (key, self.nodes[key]['sha256'])
                recorded.setdefault(owner, set()).add(digest)
                if actual is not None and actual != digest:
                    stale.add(edge)
                    if applies and key != target:
                        reached.append(target)
                    if self.nodes[owner]['status'] != 'invalid':
                        self.nodes[owner]['status'] = 'stale'
            if active:
                users.setdefault(source, []).append(target)
                if self.nodes[source]['status'] in ('missing', 'invalid'):
                    reached.append(target)
        for key in self.library:
            self.nodes.pop(key, None)
        for key, digests in recorded.items():
            node = self.nodes[key]
            if node['sha256'] is None and len(digests) == 1:
                node['sha256'] = next(iter(digests))
            elif node['sha256'] is None and node['status'] == 'unchecked':
                node['status'] = 'stale'  # Different hashes for one file cannot all be right.
        self.propagate(users, reached)
        return stale

    def propagate(self, users, reached):
        seen = set()
        while reached:
            key = reached.pop()
            if key not in seen:
                seen.add(key)
                if self.nodes[key]['status'] in ('verified', 'unchecked', 'step'):
                    self.nodes[key]['status'] = 'affected'
                reached += users.get(key, [])


def _files(value):
    """Yield file-shaped records from a validated manifest."""
    if isinstance(value, dict):
        if value.keys() - {'media_type'} == {'path', 'sha256', 'bytes'}:
            yield value
        else:
            for child in value.values():
                yield from _files(child)
    elif isinstance(value, list):
        for child in value:
            yield from _files(child)


def build_graph(files, root=None, *, check_files=True):
    """Return nodes and edges in a fixed order for the given manifest paths."""
    try:
        import jsonschema  # noqa: F401
    except ImportError as exc:
        raise RigError('STUDIO_GRAPH_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage='studio-graph') from exc
    files = [Path(path) for path in files]
    require(bool(files), 'STUDIO_GRAPH_INPUT', 'Name at least one manifest.', stage='studio-graph')
    with _path_errors():
        root = Path(root).resolve() if root is not None else files[0].parent.resolve()
        require(root.is_dir(), 'STUDIO_GRAPH_ROOT', 'Choose an existing project directory.', stage='studio-graph')
        paths = set()
        for path in files:
            directory = path.parent.resolve()
            require(directory.is_relative_to(root), 'STUDIO_GRAPH_PATH', 'Manifest is outside the selected project root.',
                    asset=path.name, stage='studio-graph')
            paths.add((directory / path.name).relative_to(root).as_posix())
    graph = _Graph(root, check_files)
    for path in sorted(paths):
        graph.supplied(path)
    stale = graph.finish()
    keys = sorted(graph.nodes)
    names = {key: 'n' + str(index) for index, key in enumerate(keys, 1)}
    nodes = []
    for key in keys:
        node = graph.nodes[key]
        nodes.append(dict(id=names[key], title=node['title'], kind=node['kind'],
                          path=key[1] if key[0] == 'file' else None, sha256=node['sha256'], status=node['status']))
    edges = [dict(source=names[source], target=names[target], stale=(source, target) in stale)
             for source, target in sorted(graph.edges)]
    return dict(nodes=nodes, edges=edges)


def _visible(text):
    """Spell out control, formatting and unassigned characters, which could hide or reorder text."""
    return ''.join('U+%04X' % ord(char) if unicodedata.category(char)[0] == 'C' or
                   unicodedata.category(char) in ('Zl', 'Zp') else char for char in text)


def _lines(node):
    digest = node['sha256']
    return [_visible(line) for line in
            (node['title'], node['kind'], node['path'],
             'sha256 ' + digest[:HASH_PREFIX] if digest else None, 'status ' + node['status']) if line]


def _mermaid_text(text):
    """Encode all ASCII punctuation that Mermaid, its Markdown or its directives could read."""
    # Some Mermaid 11 releases parse even quoted labels as Markdown.
    markdown_start = re.match(r'^ {0,3}(?:[0-9]{1,9}[.)]|[-+*]|#{1,6})(?=[ \t]|$)', text)
    text = ''.join(char if char.isalnum() or char in ' ./-' or ord(char) > 127 else '#%d;' % ord(char)
                   for char in text)
    # Mermaid looks for $$formulas$$ and fa:fa-icons after decoding; an invisible joiner splits them.
    text = re.sub('(?<=#36;)(?=#36;)|(?<=#58;)(?=fa)', '#8288;', text)
    return '#8288;' + text if markdown_start else text


def to_mermaid(graph):
    lines = ['flowchart LR']
    lines += ['  %s["%s"]:::%s' % (node['id'], '<br/>'.join(map(_mermaid_text, _lines(node))), node['status'])
              for node in graph['nodes']]
    lines += ['  %s %s %s' % (edge['source'], '-.->|hash differs|' if edge['stale'] else '-->', edge['target'])
              for edge in graph['edges']]
    used = {node['status'] for node in graph['nodes']}
    lines += ['  classDef %s fill:%s,stroke:%s,color:#000000' % (name, *colors)
              for name, colors in STATUSES.items() if name in used]
    return '\n'.join(lines) + '\n'


def _dot_text(text):
    # Graphviz also decodes HTML entities inside labels.
    return text.replace('&', '&amp;').replace('\\', '\\\\').replace('"', '\\"')


def to_dot(graph):
    lines = ['digraph studio {', '  graph [rankdir=LR, charset="UTF-8"];',
             '  node [shape=box, style=filled, fontcolor="#000000"];']
    for node in graph['nodes']:
        fill, border = STATUSES[node['status']]
        lines.append('  %s [label="%s", fillcolor="%s", color="%s"];' %
                     (node['id'], '\\n'.join(map(_dot_text, _lines(node))), fill, border))
    for edge in graph['edges']:
        style = ' [style=dashed, color="#922b21", label="hash differs"]' if edge['stale'] else ''
        lines.append('  %s -> %s%s;' % (edge['source'], edge['target'], style))
    return '\n'.join([*lines, '}']) + '\n'


FORMATS = {'mermaid': to_mermaid, 'dot': to_dot}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--file', required=True, action='append', help='Manifest to start from; repeat for more.')
    parser.add_argument('--root', help='Common root of every referenced path (default: directory of the first file).')
    parser.add_argument('--format', choices=FORMATS, default='mermaid')
    parser.add_argument('--no-check', action='store_true', help='Read only the named manifests.')
    parser.add_argument('--output', help='New file for the graph; without it the graph goes to standard output.')
    args = parser.parse_args(argv)
    try:
        graph = build_graph(args.file, args.root, check_files=not args.no_check)
        payload = FORMATS[args.format](graph).encode('utf-8')
        if args.output is None:
            sys.stdout.buffer.write(payload)
            sys.stdout.buffer.flush()
            return 0
        try:
            with open(args.output, 'xb') as stream:
                stream.write(payload)
        except FileExistsError as exc:
            raise RigError('STUDIO_GRAPH_OUTPUT', 'The output file already exists.', asset=Path(args.output).name,
                           stage='studio-graph') from exc
        statuses = Counter(node['status'] for node in graph['nodes'])
        print(json.dumps(dict(ok=True, schema_version=1, format=args.format, bytes=len(payload),
                              sha256=hashlib.sha256(payload).hexdigest(), nodes=len(graph['nodes']),
                              edges=len(graph['edges']), statuses={name: statuses[name] for name in STATUSES},
                              files_checked=not args.no_check, network_calls=False), indent=2))
        return 0
    except RigError as exc:
        error = exc.report
        if error['code'] == 'RIG_PAYLOAD_IO' and isinstance(exc.__cause__, OSError):
            # open_payload may embed the operating system's filename in its message.
            error = dict(error, message='Cannot read the input file.', errno=exc.__cause__.errno)
    except OSError as exc:
        error = dict(code='STUDIO_GRAPH_IO', message='Cannot read or write the graph files.', errno=exc.errno)
    except (ValueError, ArithmeticError, RecursionError) as exc:
        error = dict(code='STUDIO_GRAPH_INPUT', message='The manifest cannot be read: ' + type(exc).__name__)
    print(json.dumps(dict(ok=False, error=error), indent=2), file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
